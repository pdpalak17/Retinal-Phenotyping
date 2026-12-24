"""Step 3 Anomaly Detection Ablations (one change at a time, normal training images only).

Invariants:
- Every scaler, PCA, covariance matrix, kNN index, PatchCore coreset, colour gain,
  quality regression, and score normalization reference is fitted strictly on NORMAL
  training images (split == 'train' & Disease_Risk == 0, n = 394).
- All hyperparameters (k, PCA dim, top-q% patch fraction, shrinkage tau) and model
  selection are locked on validation (splitting raw vs quality-adjusted, judged
  primarily on val quality-adjusted AUROC) before evaluating test.
- Retina-specific encoder ClementP/FundusDRGrading-vit_small_patch14_dinov2 (MIT,
  pretrained on APTOS/EYEPACS/IDRID/DDR) has ZERO RFMiD overlap.
- FLAIR (davanstrien/flair, Apache-2.0) includes RFMiD in its 38-dataset assembly;
  it is reported transparently as overlap_with_RFMiD=True and excluded from unbiased
  selection.

Phases:
  --phase select     Fit on normal train, tune & lock selection on val.
  --phase eval_test  Score test overall & per-camera with 95% CIs at val 95%-sens threshold.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    CV_FEATURE_NAMES,
    SEED,
    apply_colour_gains,
    build_quality_design,
    compute_colour_gains,
    compute_fov_masks,
    evaluate_binary_with_ci,
    find_threshold_for_sensitivity,
    load_metadata_and_labels,
    load_variant_arrays,
    residualize_score,
    robust_z,
    robust_z_by_camera,
)


# --------------------------------------------------------- Retina DINOv2 ViT-S/14
class _Attn(nn.Module):
    def __init__(self, dim=384, num_heads=6):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        return self.proj((attn @ v).transpose(1, 2).reshape(B, N, C))


class _LayerScale(nn.Module):
    def __init__(self, dim=384):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * self.gamma


class _MLP(nn.Module):
    def __init__(self, dim=384, hidden=1536):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class _Block(nn.Module):
    def __init__(self, dim=384):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _Attn(dim)
        self.ls1 = _LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _MLP(dim)
        self.ls2 = _LayerScale(dim)

    def forward(self, x):
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class _PatchEmbed(nn.Module):
    def __init__(self, dim=384):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=14, stride=14)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class DinoViTSmall(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = _PatchEmbed(384)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 384))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1297, 384))
        self.blocks = nn.ModuleList([_Block(384) for _ in range(12)])
        self.norm = nn.LayerNorm(384, eps=1e-6)

    def forward_features(self, x):
        B, _, H, W = x.shape
        x = self.patch_embed(x)
        x = torch.cat([self.cls_token.expand(B, -1, -1), x], dim=1)
        gh, gw = H // 14, W // 14
        if x.shape[1] != self.pos_embed.shape[1]:
            cls_pos = self.pos_embed[:, :1]
            pat_pos = self.pos_embed[:, 1:].reshape(1, 36, 36, 384).permute(0, 3, 1, 2)
            pat_pos = F.interpolate(pat_pos, size=(gh, gw), mode="bicubic", align_corners=False)
            pos = torch.cat([cls_pos, pat_pos.permute(0, 2, 3, 1).reshape(1, gh * gw, 384)], dim=1)
        else:
            pos = self.pos_embed
        x = x + pos
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x[:, 0], x[:, 1:].reshape(B, gh, gw, 384)


def load_dinov2_retinal(device: torch.device) -> nn.Module:
    p = hf_hub_download("ClementP/FundusDRGrading-vit_small_patch14_dinov2", "model.safetensors")
    sd = {k: v for k, v in load_file(p).items() if not k.startswith("head.")}
    m = DinoViTSmall()
    m.load_state_dict(sd, strict=True)
    return m.to(device).eval()


def load_flair_resnet50(device: torch.device) -> nn.Module:
    p = hf_hub_download("davanstrien/flair", "flair_resnet.pth")
    ck = torch.load(p, map_location="cpu", weights_only=False)
    r50 = models.resnet50(weights=None)
    sd = {k.replace("vision_model.model.", ""): v for k, v in ck.items() if k.startswith("vision_model.model.")}
    r50.load_state_dict(sd, strict=False)
    r50.fc = nn.Identity()
    return r50.to(device).eval()


# --------------------------------------------------------- Feature extraction
@torch.no_grad()
def extract_mobilenet_global_and_patches(rgb_384, masks_384, cache_dir: Path, device: torch.device):
    p_g = cache_dir / "anom_mobilenet_global.npy"
    p_p = cache_dir / "anom_mobilenet_patches_24.npy"
    p_m = cache_dir / "anom_mobilenet_pmask_24.npy"
    if p_g.exists() and p_p.exists() and p_m.exists():
        return np.load(p_g), np.load(p_p), np.load(p_m)

    net = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT).to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    n = len(rgb_384)
    # Stage 7 (32 ch, 48x48) + Stage 14 (96 ch, 24x24) -> 128 ch at 24x24
    glob = np.empty((n, 1280), dtype=np.float32)
    patches = np.empty((n, 24, 24, 128), dtype=np.float16)
    pmasks = np.empty((n, 24, 24), dtype=bool)
    for s in range(0, n, 16):
        idx = slice(s, min(s + 16, n))
        x = torch.from_numpy(rgb_384[idx]).permute(0, 3, 1, 2).float().to(device) / 255.0
        xn = (x - mean) / std
        h = xn
        f7 = f14 = None
        for i, layer in enumerate(net.features):
            h = layer(h)
            if i == 6:
                f7 = F.avg_pool2d(h, kernel_size=2, stride=2)  # 48x48 -> 24x24
            elif i == 13:
                f14 = h  # 24x24
        glob[idx] = F.normalize(h.mean(dim=(2, 3)), dim=1).cpu().numpy()
        p_feat = F.normalize(torch.cat([f7, f14], dim=1), dim=1).permute(0, 2, 3, 1)
        patches[idx] = p_feat.cpu().numpy().astype(np.float16)

        m_t = torch.from_numpy(masks_384[idx]).unsqueeze(1).float().to(device)
        # Strict FOV mask at 24x24: require entire 16x16 receptive patch inside FOV
        pm = (F.avg_pool2d(m_t, kernel_size=16, stride=16) > 0.90)[:, 0].cpu().numpy()
        pmasks[idx] = pm

    np.save(p_g, glob)
    np.save(p_p, patches)
    np.save(p_m, pmasks)
    return glob, patches, pmasks


@torch.no_grad()
def extract_dinov2_global_and_patches(rgb_384, masks_384, cache_dir: Path, device: torch.device):
    p_g = cache_dir / "anom_dinov2_global.npy"
    p_p = cache_dir / "anom_dinov2_patches_27.npy"
    p_m = cache_dir / "anom_dinov2_pmask_27.npy"
    if p_g.exists() and p_p.exists() and p_m.exists():
        return np.load(p_g), np.load(p_p), np.load(p_m)

    model = load_dinov2_retinal(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    n = len(rgb_384)
    glob = np.empty((n, 768), dtype=np.float32)  # [CLS (384), mean FOV patch (384)]
    patches = np.empty((n, 27, 27, 384), dtype=np.float16)
    pmasks = np.empty((n, 27, 27), dtype=bool)
    for s in range(0, n, 16):
        idx = slice(s, min(s + 16, n))
        x = torch.from_numpy(rgb_384[idx]).permute(0, 3, 1, 2).float().to(device) / 255.0
        x378 = F.interpolate(x, size=(378, 378), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        xn = (x378 - mean) / std
        cls_tok, pat_tok = model.forward_features(xn)  # (B,384), (B,27,27,384)
        m_t = torch.from_numpy(masks_384[idx]).unsqueeze(1).float().to(device)
        m378 = F.interpolate(m_t, size=(378, 378), mode="nearest")
        pm = (F.avg_pool2d(m378, kernel_size=14, stride=14) > 0.90)[:, 0]  # (B,27,27)
        pm_f = pm.unsqueeze(-1).float()
        pat_mean = (pat_tok * pm_f).sum(dim=(1, 2)) / pm_f.sum(dim=(1, 2)).clamp_min(1.0)
        g_cat = torch.cat([F.normalize(cls_tok, dim=1), F.normalize(pat_mean, dim=1)], dim=1)
        glob[idx] = F.normalize(g_cat, dim=1).cpu().numpy()
        patches[idx] = F.normalize(pat_tok, dim=-1).cpu().numpy().astype(np.float16)
        pmasks[idx] = pm.cpu().numpy()

    np.save(p_g, glob)
    np.save(p_p, patches)
    np.save(p_m, pmasks)
    return glob, patches, pmasks


@torch.no_grad()
def extract_flair_global(rgb_384, cache_dir: Path, device: torch.device):
    p_g = cache_dir / "anom_flair_global.npy"
    if p_g.exists():
        return np.load(p_g)
    model = load_flair_resnet50(device)
    n = len(rgb_384)
    glob = np.empty((n, 2048), dtype=np.float32)
    for s in range(0, n, 16):
        idx = slice(s, min(s + 16, n))
        x = torch.from_numpy(rgb_384[idx]).permute(0, 3, 1, 2).float().to(device) / 255.0
        # FLAIR uses [0, 1] normalized 512x512 inputs (or 384x384)
        x512 = F.interpolate(x, size=(512, 512), mode="bilinear", align_corners=False)
        f = model(x512)
        glob[idx] = F.normalize(f, dim=1).cpu().numpy()
    np.save(p_g, glob)
    return glob


# --------------------------------------------------------- Anomaly scorers
def score_knn(emb: np.ndarray, tr_norm: np.ndarray, k: int) -> np.ndarray:
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(emb[tr_norm])
    d, _ = nn.kneighbors(emb)
    return np.where(tr_norm, d[:, 1 : k + 1].mean(1), d[:, :k].mean(1))


def score_mahalanobis(emb: np.ndarray, tr_norm: np.ndarray, pca_dim: int) -> np.ndarray:
    pca = PCA(n_components=min(pca_dim, emb[tr_norm].shape[0] - 1, emb.shape[1]), random_state=SEED).fit(emb[tr_norm])
    Z = pca.transform(emb)
    lw = LedoitWolf().fit(Z[tr_norm])
    return np.sqrt(np.maximum(lw.mahalanobis(Z), 0.0))


def greedy_coreset_indices(feats: np.ndarray, n_select: int, device: torch.device) -> np.ndarray:
    """Fast GPU greedy k-center coreset selection on normalized patches."""
    rng = np.random.default_rng(SEED)
    N = len(feats)
    if N <= n_select:
        return np.arange(N)
    # Pre-subsample randomly to <=25k patches if huge so greedy k-center finishes in seconds
    if N > 25000:
        pool_idx = rng.choice(N, size=25000, replace=False)
        pool = torch.from_numpy(feats[pool_idx].astype(np.float32)).to(device)
    else:
        pool_idx = np.arange(N)
        pool = torch.from_numpy(feats.astype(np.float32)).to(device)
    chosen = [int(rng.integers(0, len(pool)))]
    min_d = torch.cdist(pool, pool[chosen[0] : chosen[0] + 1]).squeeze(1)
    for _ in range(1, n_select):
        nxt = int(torch.argmax(min_d).item())
        chosen.append(nxt)
        d = torch.cdist(pool, pool[nxt : nxt + 1]).squeeze(1)
        min_d = torch.minimum(min_d, d)
    return pool_idx[np.array(chosen)]


def compute_patchcore_dist_matrix(patches: np.ndarray, pmasks: np.ndarray, tr_norm: np.ndarray,
                                  n_coreset: int, device: torch.device):
    """Build normal-train PatchCore coreset and return per-image sorted patch distances (descending)."""
    tr_patches = patches[tr_norm]
    tr_masks = pmasks[tr_norm]
    bank_raw = tr_patches[tr_masks]
    sel = greedy_coreset_indices(bank_raw, n_coreset, device)
    bank = torch.from_numpy(bank_raw[sel].astype(np.float32)).to(device)  # (M, C)

    # Pre-collect per-image nearest distances for every valid patch
    per_img_dists = []
    with torch.no_grad():
        for i in range(len(patches)):
            m = pmasks[i]
            if not m.any():
                m = np.ones_like(m, dtype=bool)
            pts = torch.from_numpy(patches[i][m].astype(np.float32)).to(device)  # (P, C)
            dmat = torch.cdist(pts, bank)  # (P, M)
            if tr_norm[i]:
                # Exclude exact self-match if the patch is in the coreset (distance ~ 0)
                top2, _ = torch.topk(dmat, k=2, dim=1, largest=False)
                d = torch.where(top2[:, 0] < 1e-5, top2[:, 1], top2[:, 0])
            else:
                d = dmat.min(dim=1).values
            per_img_dists.append(np.sort(d.cpu().numpy())[::-1])  # descending
    return per_img_dists


def aggregate_patch_dists(per_img_dists, top_frac: float) -> np.ndarray:
    scores = np.empty(len(per_img_dists), dtype=np.float64)
    for i, ds in enumerate(per_img_dists):
        k = 1 if top_frac <= 0 else max(1, int(np.ceil(top_frac * len(ds))))
        scores[i] = float(ds[:k].mean())
    return scores


def normalize_and_qadj(raw_score: np.ndarray, cams: np.ndarray, tr_norm: np.ndarray, Q: np.ndarray,
                       mode: str = "camera", tau: float = 0.0, log_transform: bool = True):
    x = np.log(np.maximum(raw_score, 1e-12)) if log_transform else np.asarray(raw_score, dtype=np.float64)
    if mode == "global":
        normed = robust_z(x, x[tr_norm])
    else:
        normed = robust_z_by_camera(x, cams, tr_norm, tau=tau)
    adj = residualize_score(normed, Q, tr_norm, alpha=10.0)
    qadj = robust_z(adj, adj[tr_norm])
    return normed, qadj


# --------------------------------------------------------- Phases
def run_select(root: Path, cache_dir: Path, out_dir: Path, device: torch.device):
    meta = load_metadata_and_labels(root)
    splits = meta["split"].values
    y = meta["Disease_Risk"].values.astype(int)
    tr_norm = (splits == "train") & (y == 0)
    va_mask = splits == "val"
    te_mask = splits == "test"

    # Use E5 (v2_maskpad_high) which achieved the highest val AUROC in corrected baselines
    _, rgb_emb, cv_feats, cams = load_variant_arrays(root, "v2_maskpad_high", "high")
    masks_384 = compute_fov_masks(rgb_emb)
    gains = compute_colour_gains(rgb_emb, masks_384, cams, tr_norm, tau=30.0)
    rgb_384_h = apply_colour_gains(rgb_emb, masks_384, cams, gains)

    df_cv = pd.DataFrame(cv_feats, columns=CV_FEATURE_NAMES)
    Q = build_quality_design(df_cv, cams, tr_norm)

    print("Extracting / loading MobileNetV2 global + PatchCore features...", flush=True)
    mn_glob, mn_pat, mn_pm = extract_mobilenet_global_and_patches(rgb_384_h, masks_384, cache_dir, device)
    print("Extracting / loading retinal DINOv2 (no RFMiD overlap) features...", flush=True)
    dv_glob, dv_pat, dv_pm = extract_dinov2_global_and_patches(rgb_384_h, masks_384, cache_dir, device)
    print("Extracting / loading FLAIR ResNet50 (overlap_with_RFMiD=True) features...", flush=True)
    fl_glob = extract_flair_global(rgb_384_h, cache_dir, device)

    print("Precomputing PatchCore distance matrices...", flush=True)
    mn_pdists = compute_patchcore_dist_matrix(mn_pat, mn_pm, tr_norm, n_coreset=4096, device=device)
    dv_pdists = compute_patchcore_dist_matrix(dv_pat, dv_pm, tr_norm, n_coreset=4096, device=device)

    preds_store = {}
    val_rows = []

    def register_run(run_id, encoder_name, overlap_rfmid, raw_sc, qadj_sc, tuned_param):
        val_raw_auc = float(roc_auc_score(y[va_mask], raw_sc[va_mask]))
        val_qadj_auc = float(roc_auc_score(y[va_mask], qadj_sc[va_mask]))
        thr_r, vs_r, vsp_r = find_threshold_for_sensitivity(y[va_mask], raw_sc[va_mask], 0.95)
        thr_q, vs_q, vsp_q = find_threshold_for_sensitivity(y[va_mask], qadj_sc[va_mask], 0.95)
        val_rows.append({
            "run": run_id,
            "encoder": encoder_name,
            "overlap_with_rfmid": overlap_rfmid,
            "tuned_param": tuned_param,
            "val_raw_auroc": val_raw_auc,
            "val_qadj_auroc": val_qadj_auc,
            "val_qadj_sens_at_thr": vs_q,
            "val_qadj_spec_at_thr": vsp_q,
        })
        preds_store[run_id] = {
            "encoder": encoder_name,
            "overlap_with_rfmid": overlap_rfmid,
            "tuned_param": tuned_param,
            "raw": raw_sc, "qadj": qadj_sc,
            "thr_raw": thr_r, "thr_qadj": thr_q,
            "val_raw_auroc": val_raw_auc, "val_qadj_auroc": val_qadj_auc,
            "val_raw_sens": vs_r, "val_raw_spec": vsp_r,
            "val_qadj_sens": vs_q, "val_qadj_spec": vsp_q,
        }

    # A1a: MobileNetV2 kNN, global normalization (tune k on val qadj)
    best = (-1.0, None, None, None)
    for k in (1, 3, 5, 10, 20):
        sc = score_knn(mn_glob, tr_norm, k)
        r_sc, q_sc = normalize_and_qadj(sc, cams, tr_norm, Q, mode="global")
        auc = float(roc_auc_score(y[va_mask], q_sc[va_mask]))
        if auc > best[0]:
            best = (auc, k, r_sc, q_sc)
    register_run("A1a_mobilenet_knn_global", "MobileNetV2 (ImageNet)", False, best[2], best[3], f"k={best[1]},norm=global")

    # A1b: MobileNetV2 kNN, per-camera normalization (tune k and tau on val qadj)
    best = (-1.0, None, None, None, None)
    for k in (1, 3, 5, 10, 20):
        sc = score_knn(mn_glob, tr_norm, k)
        for tau in (0.0, 10.0, 30.0):
            r_sc, q_sc = normalize_and_qadj(sc, cams, tr_norm, Q, mode="camera", tau=tau)
            auc = float(roc_auc_score(y[va_mask], q_sc[va_mask]))
            if auc > best[0]:
                best = (auc, k, tau, r_sc, q_sc)
    register_run("A1b_mobilenet_knn_camnorm", "MobileNetV2 (ImageNet)", False, best[3], best[4],
                 f"k={best[1]},tau={best[2]}")

    # A2: MobileNetV2 Mahalanobis (tune pca_dim and tau on val qadj)
    best = (-1.0, None, None, None, None)
    for dim in (32, 64, 128):
        sc = score_mahalanobis(mn_glob, tr_norm, dim)
        for tau in (0.0, 10.0, 30.0):
            r_sc, q_sc = normalize_and_qadj(sc, cams, tr_norm, Q, mode="camera", tau=tau)
            auc = float(roc_auc_score(y[va_mask], q_sc[va_mask]))
            if auc > best[0]:
                best = (auc, dim, tau, r_sc, q_sc)
    register_run("A2_mobilenet_mahalanobis", "MobileNetV2 (ImageNet)", False, best[3], best[4],
                 f"dim={best[1]},tau={best[2]}")

    # A3: MobileNetV2 PatchCore-style spatial patch scoring
    best = (-1.0, None, None, None, None)
    for qf in (0.0, 0.01, 0.05, 0.10):
        sc = aggregate_patch_dists(mn_pdists, qf)
        for tau in (0.0, 10.0, 30.0):
            r_sc, q_sc = normalize_and_qadj(sc, cams, tr_norm, Q, mode="camera", tau=tau)
            auc = float(roc_auc_score(y[va_mask], q_sc[va_mask]))
            if auc > best[0]:
                best = (auc, qf, tau, r_sc, q_sc)
    register_run("A3_mobilenet_patchcore", "MobileNetV2 (ImageNet)", False, best[3], best[4],
                 f"top_frac={best[1]},tau={best[2]}")

    # A4a: Retina-specific DINOv2 kNN (global norm vs per-camera norm)
    best = (-1.0, None, None, None)
    for k in (1, 3, 5, 10, 20):
        sc = score_knn(dv_glob, tr_norm, k)
        r_sc, q_sc = normalize_and_qadj(sc, cams, tr_norm, Q, mode="global")
        auc = float(roc_auc_score(y[va_mask], q_sc[va_mask]))
        if auc > best[0]:
            best = (auc, k, r_sc, q_sc)
    register_run("A4a_dinov2_retinal_knn_global", "FundusDRGrading-ViTS14 (no RFMiD)", False, best[2], best[3],
                 f"k={best[1]},norm=global")

    best = (-1.0, None, None, None, None)
    for k in (1, 3, 5, 10, 20):
        sc = score_knn(dv_glob, tr_norm, k)
        for tau in (0.0, 10.0, 30.0):
            r_sc, q_sc = normalize_and_qadj(sc, cams, tr_norm, Q, mode="camera", tau=tau)
            auc = float(roc_auc_score(y[va_mask], q_sc[va_mask]))
            if auc > best[0]:
                best = (auc, k, tau, r_sc, q_sc)
    register_run("A4b_dinov2_retinal_knn_camnorm", "FundusDRGrading-ViTS14 (no RFMiD)", False, best[3], best[4],
                 f"k={best[1]},tau={best[2]}")

    # A4c: Retina-specific DINOv2 Mahalanobis
    best = (-1.0, None, None, None, None)
    for dim in (32, 64, 128):
        sc = score_mahalanobis(dv_glob, tr_norm, dim)
        for tau in (0.0, 10.0, 30.0):
            r_sc, q_sc = normalize_and_qadj(sc, cams, tr_norm, Q, mode="camera", tau=tau)
            auc = float(roc_auc_score(y[va_mask], q_sc[va_mask]))
            if auc > best[0]:
                best = (auc, dim, tau, r_sc, q_sc)
    register_run("A4c_dinov2_retinal_mahalanobis", "FundusDRGrading-ViTS14 (no RFMiD)", False, best[3], best[4],
                 f"dim={best[1]},tau={best[2]}")

    # A4d: Retina-specific DINOv2 PatchCore-style spatial patch scoring
    best = (-1.0, None, None, None, None)
    for qf in (0.0, 0.01, 0.05, 0.10):
        sc = aggregate_patch_dists(dv_pdists, qf)
        for tau in (0.0, 10.0, 30.0):
            r_sc, q_sc = normalize_and_qadj(sc, cams, tr_norm, Q, mode="camera", tau=tau)
            auc = float(roc_auc_score(y[va_mask], q_sc[va_mask]))
            if auc > best[0]:
                best = (auc, qf, tau, r_sc, q_sc)
    register_run("A4d_dinov2_retinal_patchcore", "FundusDRGrading-ViTS14 (no RFMiD)", False, best[3], best[4],
                 f"top_frac={best[1]},tau={best[2]}")

    # A5: Complementary fusion on unbiased retinal DINOv2 (global + patchcore)
    best_dv_glob_id = max(
        ["A4b_dinov2_retinal_knn_camnorm", "A4c_dinov2_retinal_mahalanobis"],
        key=lambda r: preds_store[r]["val_qadj_auroc"],
    )
    g_raw = preds_store[best_dv_glob_id]["raw"]
    p_raw = preds_store["A4d_dinov2_retinal_patchcore"]["raw"]
    best = (-1.0, None, None, None)
    for w in (0.25, 0.5, 0.75):
        comb_raw = w * g_raw + (1.0 - w) * p_raw
        adj = residualize_score(comb_raw, Q, tr_norm, alpha=10.0)
        comb_qadj = robust_z(adj, adj[tr_norm])
        auc = float(roc_auc_score(y[va_mask], comb_qadj[va_mask]))
        if auc > best[0]:
            best = (auc, w, comb_raw, comb_qadj)
    register_run("A5_dinov2_global_plus_patchcore", "FundusDRGrading-ViTS14 (no RFMiD)", False, best[2], best[3],
                 f"w_global={best[1]} ({best_dv_glob_id}+patchcore)")

    # A6 (overlap reference only): FLAIR ResNet50 kNN & Mahalanobis
    best = (-1.0, None, None, None, None)
    for k in (1, 3, 5, 10, 20):
        sc = score_knn(fl_glob, tr_norm, k)
        for tau in (0.0, 10.0, 30.0):
            r_sc, q_sc = normalize_and_qadj(sc, cams, tr_norm, Q, mode="camera", tau=tau)
            auc = float(roc_auc_score(y[va_mask], q_sc[va_mask]))
            if auc > best[0]:
                best = (auc, k, tau, r_sc, q_sc)
    register_run("A6a_flair_knn_overlap_ref", "FLAIR-ResNet50 (OVERLAPS RFMiD)", True, best[3], best[4],
                 f"k={best[1]},tau={best[2]}")

    best = (-1.0, None, None, None, None)
    for dim in (32, 64, 128):
        sc = score_mahalanobis(fl_glob, tr_norm, dim)
        for tau in (0.0, 10.0, 30.0):
            r_sc, q_sc = normalize_and_qadj(sc, cams, tr_norm, Q, mode="camera", tau=tau)
            auc = float(roc_auc_score(y[va_mask], q_sc[va_mask]))
            if auc > best[0]:
                best = (auc, dim, tau, r_sc, q_sc)
    register_run("A6b_flair_mahalanobis_overlap_ref", "FLAIR-ResNet50 (OVERLAPS RFMiD)", True, best[3], best[4],
                 f"dim={best[1]},tau={best[2]}")

    torch.save(preds_store, cache_dir / "anomaly_step3_preds.pt")
    val_df = pd.DataFrame(val_rows).sort_values("val_qadj_auroc", ascending=False)
    val_df.to_csv(out_dir / "anomaly_step3_val_leaderboard.csv", index=False)

    unbiased = val_df[~val_df["overlap_with_rfmid"]]
    best_unbiased = unbiased.iloc[0]
    sel = {
        "selected_anomaly_run_by_val_qadj": str(best_unbiased["run"]),
        "selected_val_qadj_auroc": float(best_unbiased["val_qadj_auroc"]),
        "selected_val_raw_auroc": float(best_unbiased["val_raw_auroc"]),
        "note": "Model selection locked strictly on validation quality-adjusted AUROC among encoders with zero RFMiD pretraining overlap.",
    }
    (out_dir / "anomaly_val_selection.json").write_text(json.dumps(sel, indent=2), encoding="utf-8")
    print("\n=== Anomaly Step 3 Validation Leaderboard ===")
    print(val_df.round(4).to_string(index=False))
    print("\nLocked selection:", json.dumps(sel, indent=2), flush=True)


def run_eval_test(root: Path, cache_dir: Path, out_dir: Path):
    meta = load_metadata_and_labels(root)
    splits = meta["split"].values
    y = meta["Disease_Risk"].values.astype(int)
    te_mask = splits == "test"
    _, _, cv_feats, cams = load_variant_arrays(root, "v2_maskpad_high", "high")
    cam_cats = sorted(np.unique(cams))

    preds_store = torch.load(cache_dir / "anomaly_step3_preds.pt", weights_only=False)
    sel = json.loads((out_dir / "anomaly_val_selection.json").read_text(encoding="utf-8"))

    test_rows, per_cam_rows = [], []
    for run_id, d in preds_store.items():
        for score_kind, sc, thr_key, v_auc_k, vs_k, vsp_k in [
            ("raw", d["raw"], "thr_raw", "val_raw_auroc", "val_raw_sens", "val_raw_spec"),
            ("quality_adjusted", d["qadj"], "thr_qadj", "val_qadj_auroc", "val_qadj_sens", "val_qadj_spec"),
        ]:
            res = evaluate_binary_with_ci(y[te_mask], sc[te_mask], d[thr_key], n_boot=1000, seed=SEED)
            test_rows.append({
                "run": run_id,
                "encoder": d["encoder"],
                "overlap_with_rfmid": d["overlap_with_rfmid"],
                "val_selected": run_id == sel["selected_anomaly_run_by_val_qadj"],
                "score_type": score_kind,
                "tuned_param": d["tuned_param"],
                "val_auroc": d[v_auc_k],
                "val_sens_at_thr": d[vs_k],
                "val_spec_at_thr": d[vsp_k],
                **res,
            })
            for cam in cam_cats:
                cm = te_mask & (cams == cam)
                res_c = evaluate_binary_with_ci(y[cm], sc[cm], d[thr_key], n_boot=1000, seed=SEED)
                per_cam_rows.append({
                    "run": run_id,
                    "score_type": score_kind,
                    "camera": cam,
                    **res_c,
                })

    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(out_dir / "anomaly_step3_test.csv", index=False)
    pd.DataFrame(per_cam_rows).to_csv(out_dir / "anomaly_step3_test_per_camera.csv", index=False)

    print("\n=== Anomaly Step 3 Test Results (Quality-Adjusted) ===")
    qdf = test_df[test_df["score_type"] == "quality_adjusted"].sort_values("val_auroc", ascending=False)
    print(qdf[["run", "val_selected", "overlap_with_rfmid", "val_auroc", "auroc", "ap", "sensitivity", "specificity"]].round(4).to_string(index=False))
    print("\n=== Anomaly Step 3 Test Results (Raw) ===")
    rdf = test_df[test_df["score_type"] == "raw"].sort_values("val_auroc", ascending=False)
    print(rdf[["run", "val_selected", "overlap_with_rfmid", "val_auroc", "auroc", "ap", "sensitivity", "specificity"]].round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="screening_anomaly/results")
    ap.add_argument("--phase", choices=["select", "eval_test"], required=True)
    args = ap.parse_args()

    root = Path(args.root).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(__file__).resolve().parent / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.phase == "select":
        run_select(root, cache_dir, out_dir, device)
    else:
        run_eval_test(root, cache_dir, out_dir)


if __name__ == "__main__":
    main()
