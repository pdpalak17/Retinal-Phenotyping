"""External test-only validation on Messidor-2 (zero training, tuning, or reselection).

Modes:
  --prepare_only   Extract split archive IMAGES.zip.001..004 into .cache/messidor2_images/,
                   verify MD5 overlap against RFMiD, verify S0_frozen_qe & A4d on RFMiD,
                   and precompute locked model scores on Messidor-2 images (no labels).
  (default)        Read the adjudicated Messidor-2 grades CSV from Validation Data/,
                   match by filename, report unmatched/ungradable counts, and evaluate
                   primary (referable DR >= 2) and secondary (any DR >= 1) targets with
                   patient-level 95% bootstrap CIs (resampling pairs from messidor-2.csv).
"""
import argparse
import hashlib
import io
import json
import os
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    CV_FEATURE_NAMES,
    LOG_EPS,
    QUAL_COLS,
    QUALITY_COLS,
    SEED,
    compute_colour_gains,
    compute_fov_masks,
    find_threshold_for_sensitivity,
    impute_from_fit,
    load_metadata_and_labels,
    load_variant_arrays,
    robust_z,
    robust_z_by_camera,
)
from evaluate_diagnostics import calibration_metrics
from run_anomaly_step3 import (
    aggregate_patch_dists,
    greedy_coreset_indices,
    load_dinov2_retinal,
)
from run_screening_step3 import PartialMobileNetDANN


# ------------------------------------------------ Exact E5 per-image preprocessing
def crop_fundus_roi(bgr, out_size=224):
    h, w = bgr.shape[:2]
    mask = (cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) > 10).astype(np.uint8)
    fov_coverage = float(mask.mean())
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bgr_c, mask_c = bgr, mask
    if contours:
        x, y, bw, bh = cv2.boundingRect(max(contours, key=cv2.contourArea))
        if bw > w * 0.25 and bh > h * 0.25:
            bgr_c, mask_c = bgr[y : y + bh, x : x + bw], mask[y : y + bh, x : x + bw]
    ch, cw = bgr_c.shape[:2]
    s = out_size / max(ch, cw)
    nh, nw = max(1, round(ch * s)), max(1, round(cw * s))
    res = cv2.resize(bgr_c, (nw, nh), interpolation=cv2.INTER_AREA)
    res_m = cv2.resize(mask_c, (nw, nh), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((out_size, out_size, 3), np.uint8)
    mcanvas = np.zeros((out_size, out_size), np.uint8)
    top, left = (out_size - nh) // 2, (out_size - nw) // 2
    canvas[top : top + nh, left : left + nw] = res
    mcanvas[top : top + nh, left : left + nw] = res_m
    return canvas, mcanvas, fov_coverage


def illumination_normalize(bgr, mask, sigma=28.0):
    valid = mask > 0
    out = np.zeros_like(bgr)
    if valid.any():
        labels = cv2.distanceTransformWithLabels(
            (~valid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )[1]
        coords = np.argwhere(valid)
        ys, xs = np.where(~valid)
        ids = np.clip(labels[ys, xs].astype(np.int64) - 1, 0, len(coords) - 1)
    for c in range(3):
        channel = bgr[..., c].astype(np.float32)
        if valid.any():
            filled = channel.copy()
            filled[ys, xs] = channel[coords[ids, 0], coords[ids, 1]]
            smooth = cv2.GaussianBlur(
                filled, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT101
            )
            centered = channel - smooth + float(np.median(channel[valid]))
            lo, hi = np.percentile(centered[valid], [1, 99])
            centered = (centered - lo) * (255.0 / max(float(hi - lo), 1.0))
            out[..., c] = np.clip(centered, 0, 255).astype(np.uint8) * mask.astype(np.uint8)
    return out


def mask_aware_morphology(gray, mask, kernel):
    radius = kernel.shape[0] // 2
    valid = mask > 0
    _, labels = cv2.distanceTransformWithLabels(
        (~valid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    nearest = np.zeros_like(gray)
    nearest[valid] = gray[valid]
    if valid.any():
        coords = np.argwhere(valid)
        ys, xs = np.where(~valid)
        ids = np.clip(labels[ys, xs].astype(np.int64) - 1, 0, len(coords) - 1)
        nearest[ys, xs] = gray[coords[ids, 0], coords[ids, 1]]
    padded = cv2.copyMakeBorder(nearest, radius, radius, radius, radius, cv2.BORDER_REFLECT101)
    th = cv2.morphologyEx(padded, cv2.MORPH_TOPHAT, kernel)[radius:-radius, radius:-radius]
    bh = cv2.morphologyEx(padded, cv2.MORPH_BLACKHAT, kernel)[radius:-radius, radius:-radius]
    eval_mask = (
        cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))) > 0
    )
    return th, bh, eval_mask


def extract_v2_high_single(path_str: str):
    bgr = cv2.imread(path_str, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Failed to read {path_str}")
    oh, ow = bgr.shape[:2]
    roi, mask, cov = crop_fundus_roi(bgr, 224)
    sharp_roi, sharp_mask, _ = crop_fundus_roi(bgr, 512)

    inner = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
    if inner.sum() < 100:
        inner = mask > 0
    if inner.sum() < 10:
        inner = np.ones(mask.shape, bool)

    sharp = sharp_roi[:, :, 1]
    sin = cv2.erode(sharp_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))) > 0
    if sin.sum() < 10:
        sin = sharp_mask > 0
    lap_var = float(cv2.Laplacian(sharp, cv2.CV_32F)[sin].var())
    sx = cv2.Sobel(sharp, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(sharp, cv2.CV_32F, 0, 1, ksize=3)
    sobel = float(np.sqrt(sx ** 2 + sy ** 2)[sin].mean())

    feature_bgr = illumination_normalize(roi, mask)
    rgb = cv2.cvtColor(feature_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    r, g, b = rgb[..., 0][inner], rgb[..., 1][inner], rgb[..., 2][inner]
    r_m, g_m, b_m = float(r.mean()), float(g.mean()), float(b.mean())
    lab = cv2.cvtColor(feature_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    green = feature_bgr[:, :, 1]
    g_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(green)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    th, bh, morph_mask = mask_aware_morphology(g_clahe, mask, k)
    morph_inner = inner & morph_mask
    if morph_inner.sum() < 10:
        morph_inner = inner
    th, bh = th.astype(np.float32) / 255.0, bh.astype(np.float32) / 255.0
    thv, bhv = th[morph_inner], bh[morph_inner]
    feats = np.array([
        ow, oh, ow / max(oh, 1), cov, r_m, g_m, b_m, r.std(), g.std(), b.std(),
        lab[..., 0][inner].mean() / 255.0, lab[..., 1][inner].mean() / 255.0, lab[..., 2][inner].mean() / 255.0,
        r_m / max(g_m, 1e-4), (r_m + g_m) * 0.5 - b_m, lap_var, sobel, (green[inner] < 25).mean(),
        g_clahe[inner].std(), thv.mean(), np.percentile(thv, 99), bhv.mean(), np.percentile(bhv, 99),
    ], dtype=np.float32)

    m_src, m_mask, _ = crop_fundus_roi(bgr, 384)
    m_roi = illumination_normalize(m_src, m_mask, sigma=48.0)
    rgb_384 = cv2.cvtColor(m_roi, cv2.COLOR_BGR2RGB)
    return rgb_384, feats


class _SplitZipReader(io.RawIOBase):
    def __init__(self, paths):
        self.files = [open(p, "rb") for p in paths]
        self.sizes = [os.path.getsize(p) for p in paths]
        self.offsets = []
        acc = 0
        for s in self.sizes:
            self.offsets.append((acc, acc + s))
            acc += s
        self.total = acc
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.total + offset
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.total - self.pos
        out = bytearray()
        while n > 0 and self.pos < self.total:
            for f, (lo, hi) in zip(self.files, self.offsets):
                if lo <= self.pos < hi:
                    f.seek(self.pos - lo)
                    chunk = f.read(min(n, hi - self.pos))
                    out.extend(chunk)
                    self.pos += len(chunk)
                    n -= len(chunk)
                    break
        return bytes(out)


def extract_messidor2_images(val_dir: Path, img_dir: Path):
    if img_dir.exists() and len(list(img_dir.glob("*"))) >= 1748:
        return sorted([p for p in img_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")])
    img_dir.mkdir(parents=True, exist_ok=True)
    parts = sorted(val_dir.glob("IMAGES.zip.*"))
    if not parts:
        raise FileNotFoundError(f"No IMAGES.zip.* found in {val_dir}")
    print(f"Extracting {len(parts)} split archive parts into {img_dir}...", flush=True)
    with _SplitZipReader(parts) as sr, zipfile.ZipFile(sr) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            fname = Path(info.filename).name
            if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            out_p = img_dir / fname
            if not out_p.exists():
                with zf.open(info) as src, open(out_p, "wb") as dst:
                    dst.write(src.read())
    return sorted([p for p in img_dir.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")])


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def prepare_messidor2_scores(root: Path, val_dir: Path, cache_dir: Path, device: torch.device):
    scores_cache = cache_dir / "messidor2_locked_scores.npz"
    if scores_cache.exists():
        d = np.load(scores_cache, allow_pickle=True)
        return {k: d[k] for k in d.files}

    img_dir = cache_dir / "messidor2_images"
    img_paths = extract_messidor2_images(val_dir, img_dir)
    fnames = np.array([p.name for p in img_paths])

    # Check MD5 overlap against RFMiD manifest
    man_p = root / "rfmid_outputs" / "records_manifest.json"
    rfmid_md5s = {r["md5"] for r in json.loads(man_p.read_text(encoding="utf-8"))["records"]}
    m_md5s = [md5_file(p) for p in img_paths]
    md5_overlap = int(sum(m in rfmid_md5s for m in m_md5s))
    print(f"Messidor-2 images={len(img_paths)}, MD5 overlap with RFMiD={md5_overlap}", flush=True)

    # Preprocess images (v2_maskpad_high)
    pre_cache = cache_dir / "messidor2_v2_maskpad_high.npz"
    if pre_cache.exists():
        pd_c = np.load(pre_cache)
        rgb_384, cv_feats = pd_c["rgb_384"], pd_c["cv_feats"]
    else:
        print("Preprocessing 1,748 Messidor-2 images (v2_maskpad_high)...", flush=True)
        n = len(img_paths)
        rgb_384 = np.empty((n, 384, 384, 3), dtype=np.uint8)
        cv_feats = np.empty((n, len(CV_FEATURE_NAMES)), dtype=np.float32)
        with ThreadPoolExecutor(max_workers=8) as ex:
            for i, (im, f) in enumerate(ex.map(extract_v2_high_single, [str(p) for p in img_paths])):
                rgb_384[i], cv_feats[i] = im, f
                if (i + 1) % 500 == 0 or (i + 1) == n:
                    print(f"  preprocessed {i + 1}/{n}", flush=True)
        np.savez_compressed(pre_cache, rgb_384=rgb_384, cv_feats=cv_feats)

    # --- Load RFMiD metadata & locked models
    meta = load_metadata_and_labels(root)
    splits = meta["split"].values
    y_rf = meta["Disease_Risk"].values.astype(int)
    tr_rf = splits == "train"
    va_rf = splits == "val"
    te_rf = splits == "test"
    tr_norm_rf = tr_rf & (y_rf == 0)

    _, rgb_rf, cv_rf, cams_rf = load_variant_arrays(root, "v2_maskpad_high", "high")
    df_cv_rf = pd.DataFrame(cv_rf, columns=CV_FEATURE_NAMES)
    Q_rf_raw = df_cv_rf[QUAL_COLS].values.astype(np.float64)
    Q_rf_imp = impute_from_fit(Q_rf_raw, tr_rf)
    q_med = np.nanmedian(Q_rf_raw[tr_rf], axis=0)
    q_scaler = StandardScaler().fit(Q_rf_imp[tr_rf])
    Q_rf_sc = q_scaler.transform(Q_rf_imp)

    df_cv_m = pd.DataFrame(cv_feats, columns=CV_FEATURE_NAMES)
    Q_m_raw = df_cv_m[QUAL_COLS].values.astype(np.float64)
    bad = ~np.isfinite(Q_m_raw)
    if bad.any():
        r_i, c_i = np.where(bad)
        Q_m_raw[r_i, c_i] = q_med[c_i]
    Q_m_sc = q_scaler.transform(Q_m_raw)

    # 1. S0_frozen_qe (refit deterministic sklearn pipeline on RFMiD train, verify vs cached)
    emb_rf = np.load(root / "rfmid_outputs" / "v2_maskpad_high" / "mobilenetv2_embs.npy").astype(np.float64)
    e0_sc = StandardScaler().fit(emb_rf[tr_rf])
    e0_pca = PCA(64, random_state=SEED).fit(e0_sc.transform(emb_rf[tr_rf]))
    X0_rf = np.hstack([Q_rf_sc, e0_pca.transform(e0_sc.transform(emb_rf))])
    lr0 = LogisticRegression(C=0.003, max_iter=3000, class_weight="balanced", random_state=SEED).fit(X0_rf[tr_rf], y_rf[tr_rf])

    scr_cached = torch.load(cache_dir / "screening_step3_preds.pt", weights_only=False)
    s0_te_diff = float(np.max(np.abs(lr0.predict_proba(X0_rf[te_rf])[:, 1] - scr_cached["S0_frozen_qe"]["s_te"])))
    assert s0_te_diff < 1e-9, f"S0 mismatch: {s0_te_diff}"
    s0_thr = float(scr_cached["S0_frozen_qe"]["thr"])

    # Extract frozen ImageNet MobileNetV2 embeddings on Messidor-2
    mn = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT).to(device).eval()
    mean_t = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    n = len(rgb_384)
    emb_m0 = np.empty((n, 1280), dtype=np.float32)
    for s in range(0, n, 16):
        idx = slice(s, min(s + 16, n))
        x = torch.from_numpy(rgb_384[idx]).permute(0, 3, 1, 2).float().to(device) / 255.0
        f = mn.features((x - mean_t) / std_t).mean(dim=(2, 3))
        emb_m0[idx] = F.normalize(f, dim=1).cpu().numpy()
    X0_m = np.hstack([Q_m_sc, e0_pca.transform(e0_sc.transform(emb_m0.astype(np.float64)))])
    probs_s0 = lr0.predict_proba(X0_m)[:, 1]

    # 2. S4_dann_ft & S4_dann_qe_all3cams (loaded from verified bundle)
    bundle = torch.load(cache_dir / "s4_dann_all3cams_bundle.pt", weights_only=False)
    s4_model = PartialMobileNetDANN(n_cams=bundle["n_cams"], freeze_until=14).to(device)
    s4_model.load_state_dict({k: v.to(device) for k, v in bundle["state_dict"].items()})
    s4_model.eval()
    probs_s4_ft = np.empty(n, dtype=np.float64)
    emb_m4 = np.empty((n, 1280), dtype=np.float32)
    for s in range(0, n, 16):
        idx = slice(s, min(s + 16, n))
        x = torch.from_numpy(rgb_384[idx]).permute(0, 3, 1, 2).float().to(device) / 255.0
        xn = (x - mean_t) / std_t
        logit, _, emb = s4_model(xn, adv_lambda=0.0)
        probs_s4_ft[idx] = torch.sigmoid(logit).cpu().numpy()
        emb_m4[idx] = emb.cpu().numpy()
    s4_ft_thr = float(bundle["rfmid_s4_ft_thr"])

    X4_m = np.hstack([Q_m_sc, bundle["e4_pca"].transform(bundle["e4_scaler"].transform(emb_m4.astype(np.float64)))])
    probs_s4_qe = bundle["lr_qe"].predict_proba(X4_m)[:, 1]
    s4_qe_thr = float(bundle["rfmid_s4_qe_thr"])

    # 3. A4d_dinov2_retinal_patchcore (locked normal-train coreset + RFMiD normal-train refs)
    dv_pat_rf = np.load(cache_dir / "anom_dinov2_patches_27.npy")
    dv_pm_rf = np.load(cache_dir / "anom_dinov2_pmask_27.npy")
    tr_bank_raw = dv_pat_rf[tr_norm_rf][dv_pm_rf[tr_norm_rf]]
    sel_idx = greedy_coreset_indices(tr_bank_raw, 4096, device)
    bank_t = torch.from_numpy(tr_bank_raw[sel_idx].astype(np.float32)).to(device)

    # Verify A4d reconstruction on RFMiD matches cached anomaly_step3_preds.pt
    anom_cached = torch.load(cache_dir / "anomaly_step3_preds.pt", weights_only=False)["A4d_dinov2_retinal_patchcore"]
    rf_dists = []
    for i in range(len(dv_pat_rf)):
        m = dv_pm_rf[i]
        if not m.any():
            m = np.ones_like(m, dtype=bool)
        pts = torch.from_numpy(dv_pat_rf[i][m].astype(np.float32)).to(device)
        dmat = torch.cdist(pts, bank_t)
        if tr_norm_rf[i]:
            top2, _ = torch.topk(dmat, k=2, dim=1, largest=False)
            d = torch.where(top2[:, 0] < 1e-5, top2[:, 1], top2[:, 0])
        else:
            d = dmat.min(dim=1).values
        rf_dists.append(np.sort(d.cpu().numpy())[::-1])
    rf_agg = aggregate_patch_dists(rf_dists, 0.1)
    rf_log = np.log(np.maximum(rf_agg, 1e-12))
    rf_raw_rz = robust_z_by_camera(rf_log, cams_rf, tr_norm_rf, tau=30.0)
    assert np.max(np.abs(rf_raw_rz - anom_cached["raw"])) < 1e-6, "A4d raw mismatch vs cached"

    # Build RFMiD normal-train quality design & Ridge exactly as common.build_quality_design
    cam_cats_rf = sorted(np.unique(cams_rf[tr_norm_rf]))
    q_rf_10 = np.column_stack([
        np.log(np.maximum(df_cv_rf[c].values, 0.0) + LOG_EPS[c]) if c in LOG_EPS else df_cv_rf[c].values
        for c in QUALITY_COLS
    ])
    q_rf_10 = impute_from_fit(q_rf_10, tr_norm_rf)
    q10_med = np.nanmedian(q_rf_10[tr_norm_rf], axis=0)
    dummies_rf = np.column_stack([(cams_rf == c).astype(np.float64) for c in cam_cats_rf])
    des_rf = np.hstack([q_rf_10, dummies_rf])
    des_scaler = StandardScaler().fit(des_rf[tr_norm_rf])
    Q_des_rf = des_scaler.transform(des_rf)
    ridge_q = Ridge(alpha=10.0).fit(Q_des_rf[tr_norm_rf], rf_raw_rz[tr_norm_rf])
    adj_rf = rf_raw_rz - ridge_q.predict(Q_des_rf)
    rf_qadj = robust_z(adj_rf, adj_rf[tr_norm_rf])
    assert np.max(np.abs(rf_qadj - anom_cached["qadj"])) < 1e-6, "A4d qadj mismatch vs cached"

    # Score Messidor-2 on DINOv2 PatchCore
    masks_m = compute_fov_masks(rgb_384)
    dino = load_dinov2_retinal(device)
    m_agg = np.empty(n, dtype=np.float64)
    for s in range(0, n, 16):
        idx = slice(s, min(s + 16, n))
        x = torch.from_numpy(rgb_384[idx]).permute(0, 3, 1, 2).float().to(device) / 255.0
        x378 = F.interpolate(x, size=(378, 378), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        xn = (x378 - mean_t) / std_t
        _, pat_tok = dino.forward_features(xn)  # (B, 27, 27, 384)
        pat_tok = F.normalize(pat_tok, dim=-1)
        m_t = torch.from_numpy(masks_m[idx]).unsqueeze(1).float().to(device)
        m378 = F.interpolate(m_t, size=(378, 378), mode="nearest")
        pm = (F.avg_pool2d(m378, kernel_size=14, stride=14) > 0.90)[:, 0]
        for bi in range(pat_tok.shape[0]):
            mb = pm[bi]
            if not mb.any():
                mb = torch.ones_like(mb, dtype=torch.bool)
            pts = pat_tok[bi][mb]  # (P, 384)
            d = torch.cdist(pts, bank_t).min(dim=1).values
            ds = torch.sort(d, descending=True).values
            k = max(1, int(np.ceil(0.1 * len(ds))))
            m_agg[s + bi] = float(ds[:k].mean().item())

    # Unseen camera normalization uses RFMiD normal-train global median/MAD
    m_log = np.log(np.maximum(m_agg, 1e-12))
    a4d_raw = robust_z(m_log, rf_log[tr_norm_rf])

    q_m_10 = np.column_stack([
        np.log(np.maximum(df_cv_m[c].values, 0.0) + LOG_EPS[c]) if c in LOG_EPS else df_cv_m[c].values
        for c in QUALITY_COLS
    ])
    bad10 = ~np.isfinite(q_m_10)
    if bad10.any():
        r_i, c_i = np.where(bad10)
        q_m_10[r_i, c_i] = q10_med[c_i]
    # Unseen external camera -> 0 for all 3 RFMiD camera dummies
    des_m = np.hstack([q_m_10, np.zeros((n, len(cam_cats_rf)), dtype=np.float64)])
    Q_des_m = des_scaler.transform(des_m)
    adj_m = a4d_raw - ridge_q.predict(Q_des_m)
    a4d_qadj = robust_z(adj_m, adj_rf[tr_norm_rf])

    out = {
        "filenames": fnames,
        "md5_overlap_with_rfmid": np.array([md5_overlap], dtype=np.int64),
        "orig_w": cv_feats[:, 0],
        "orig_h": cv_feats[:, 1],
        "probs_s0": probs_s0,
        "thr_s0": np.array([s0_thr]),
        "probs_s4_ft": probs_s4_ft,
        "thr_s4_ft": np.array([s4_ft_thr]),
        "probs_s4_qe": probs_s4_qe,
        "thr_s4_qe": np.array([s4_qe_thr]),
        "a4d_raw": a4d_raw,
        "thr_a4d_raw": np.array([float(anom_cached["thr_raw"])]),
        "a4d_qadj": a4d_qadj,
        "thr_a4d_qadj": np.array([float(anom_cached["thr_qadj"])]),
    }
    np.savez(scores_cache, **out)
    print(f"Saved locked Messidor-2 predictions (no labels) to {scores_cache}", flush=True)
    return out


def find_grades_csv(val_dir: Path) -> Path:
    cands = [p for p in sorted(val_dir.glob("*.csv")) if p.name.lower() != "messidor-2.csv"]
    if not cands:
        raise FileNotFoundError(
            f"No Messidor-2 DR grades CSV found in {val_dir} (only messidor-2.csv pairs file present)."
        )
    return cands[0]


def parse_grades_df(grades_path: Path):
    """Parse adjudicated Messidor-2 DR grades CSV without inventing missing values."""
    # Support comma or semicolon delimiter
    with open(grades_path, "r", encoding="utf-8-sig") as f:
        first = f.readline()
    sep = ";" if first.count(";") > first.count(",") else ","
    df = pd.read_csv(grades_path, sep=sep, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    cols_lower = {c.lower(): c for c in df.columns}

    # Identify filename/image column
    fname_col = None
    for cand in ("image_id", "image", "filename", "file", "img", "id"):
        if cand in cols_lower:
            fname_col = cols_lower[cand]
            break
    if fname_col is None:
        raise ValueError(f"Could not locate filename/image_id column in {list(df.columns)}")

    # Identify DR grade column
    grade_col = None
    for cand in ("adjudicated_dr_grade", "dr_grade", "diagnosis", "grade", "dr", "retinopathy_grade"):
        if cand in cols_lower:
            grade_col = cols_lower[cand]
            break
    if grade_col is None:
        raise ValueError(f"Could not locate DR grade column in {list(df.columns)}")

    # Optional gradability column
    gradable_col = None
    for cand in ("adjudicated_gradable", "gradable", "quality"):
        if cand in cols_lower:
            gradable_col = cols_lower[cand]
            break

    out = pd.DataFrame({
        "fname_raw": df[fname_col].astype(str).str.strip(),
        "dr_grade": pd.to_numeric(df[grade_col], errors="coerce"),
    })
    out["stem"] = out["fname_raw"].apply(lambda s: Path(s).stem)
    out["gradable"] = pd.to_numeric(df[gradable_col], errors="coerce") if gradable_col else np.nan
    return out, fname_col, grade_col, gradable_col


def patient_cluster_bootstrap(y: np.ndarray, score: np.ndarray, patient_ids: np.ndarray, threshold: float,
                              is_prob: bool, n_boot: int = 1000, seed: int = SEED):
    """Stratified patient-cluster bootstrap (resamples patients, keeping paired eyes together)."""
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=np.float64)
    patient_ids = np.asarray(patient_ids)

    pred = score >= threshold
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    tn = int((~pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())

    auroc = float(roc_auc_score(y, score))
    ap = float(average_precision_score(y, score))
    sens = float(tp / max(tp + fn, 1))
    spec = float(tn / max(tn + fp, 1))
    ppv = float(tp / max(tp + fp, 1))
    npv = float(tn / max(tn + fn, 1))

    cal = calibration_metrics(y, score, n_bins=10)[0] if is_prob else {
        "brier": np.nan, "ece_10bin": np.nan, "cal_intercept": np.nan, "cal_slope": np.nan
    }

    # Group row indices by patient_id; stratify patients by whether patient has any positive eye
    pat_to_idx = {}
    for i, pid in enumerate(patient_ids):
        pat_to_idx.setdefault(pid, []).append(i)
    pos_pats = [np.array(idxs, dtype=int) for pid, idxs in pat_to_idx.items() if any(y[i] == 1 for i in idxs)]
    neg_pats = [np.array(idxs, dtype=int) for pid, idxs in pat_to_idx.items() if not any(y[i] == 1 for i in idxs)]

    rng = np.random.default_rng(seed)
    b_auc, b_ap, b_sens, b_spec, b_ppv, b_npv = [], [], [], [], [], []
    b_brier, b_ece = [], []
    for _ in range(n_boot):
        sel_p = rng.integers(0, len(pos_pats), size=len(pos_pats))
        sel_n = rng.integers(0, len(neg_pats), size=len(neg_pats))
        idx = np.concatenate([pos_pats[i] for i in sel_p] + [neg_pats[i] for i in sel_n])
        yb, sb = y[idx], score[idx]
        if yb.min() == yb.max():
            continue
        pb = sb >= threshold
        tpb = int((pb & (yb == 1)).sum())
        fpb = int((pb & (yb == 0)).sum())
        tnb = int((~pb & (yb == 0)).sum())
        fnb = int((~pb & (yb == 1)).sum())
        b_auc.append(roc_auc_score(yb, sb))
        b_ap.append(average_precision_score(yb, sb))
        b_sens.append(tpb / max(tpb + fnb, 1))
        b_spec.append(tnb / max(tnb + fpb, 1))
        b_ppv.append(tpb / max(tpb + fpb, 1))
        b_npv.append(tnb / max(tnb + fnb, 1))
        if is_prob:
            prob_b = np.clip(sb, 1e-6, 1.0 - 1e-6)
            b_brier.append(brier_score_loss(yb, prob_b))
            edges = np.linspace(0.0, 1.0, 11)
            ece_b = 0.0
            for bi in range(10):
                lo, hi = edges[bi], edges[bi + 1]
                m = (prob_b >= lo) & (prob_b < hi) if bi < 9 else (prob_b >= lo) & (prob_b <= hi)
                if m.any():
                    ece_b += (m.sum() / len(yb)) * abs(yb[m].mean() - prob_b[m].mean())
            b_ece.append(ece_b)

    res = {
        "n_images": int(len(y)),
        "n_patients": int(len(pat_to_idx)),
        "n_pos": int((y == 1).sum()),
        "n_neg": int((y == 0).sum()),
        "prevalence": float(y.mean()),
        "threshold": float(threshold),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "auroc": auroc, "auroc_lo": float(np.percentile(b_auc, 2.5)), "auroc_hi": float(np.percentile(b_auc, 97.5)),
        "ap": ap, "ap_lo": float(np.percentile(b_ap, 2.5)), "ap_hi": float(np.percentile(b_ap, 97.5)),
        "sensitivity": sens, "sens_lo": float(np.percentile(b_sens, 2.5)), "sens_hi": float(np.percentile(b_sens, 97.5)),
        "specificity": spec, "spec_lo": float(np.percentile(b_spec, 2.5)), "spec_hi": float(np.percentile(b_spec, 97.5)),
        "ppv": ppv, "ppv_lo": float(np.percentile(b_ppv, 2.5)), "ppv_hi": float(np.percentile(b_ppv, 97.5)),
        "npv": npv, "npv_lo": float(np.percentile(b_npv, 2.5)), "npv_hi": float(np.percentile(b_npv, 97.5)),
        **cal,
    }
    if is_prob:
        res["brier_lo"] = float(np.percentile(b_brier, 2.5))
        res["brier_hi"] = float(np.percentile(b_brier, 97.5))
        res["ece_lo"] = float(np.percentile(b_ece, 2.5))
        res["ece_hi"] = float(np.percentile(b_ece, 97.5))
    else:
        res["brier_lo"] = np.nan
        res["brier_hi"] = np.nan
        res["ece_lo"] = np.nan
        res["ece_hi"] = np.nan
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--val_dir", default="Validation Data")
    ap.add_argument("--out", default="screening_anomaly/results")
    ap.add_argument("--prepare_only", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    val_dir = Path(args.val_dir).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(__file__).resolve().parent / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    scores = prepare_messidor2_scores(root, val_dir, cache_dir, device)
    if args.prepare_only:
        print("Prepared Messidor-2 locked scores (--prepare_only); waiting for grades CSV.")
        return

    grades_path = find_grades_csv(val_dir)
    gdf, fn_col, gr_col, grad_col = parse_grades_df(grades_path)

    # Load pairs CSV for patient IDs
    pairs = pd.read_csv(val_dir / "messidor-2.csv", sep=";")
    pairs.columns = [c.strip() for c in pairs.columns]
    fname_to_pid = {}
    for pid, row in pairs.iterrows():
        fname_to_pid[str(row["left"]).strip()] = pid
        fname_to_pid[str(row["right"]).strip()] = pid

    fnames = [str(x) for x in scores["filenames"]]
    img_df = pd.DataFrame({
        "fname": fnames,
        "stem": [Path(x).stem for x in fnames],
        "patient_id": [fname_to_pid.get(x, -1) for x in fnames],
        "camera_res": [f"{int(w)}x{int(h)}" for w, h in zip(scores["orig_w"], scores["orig_h"])],
    })

    # Match by case-insensitive exact filename first (e.g. .JPG vs .jpg), then stem fallback
    img_df["fname_lower"] = img_df["fname"].str.lower()
    gdf["fname_lower"] = gdf["fname_raw"].str.lower()
    exact_match = img_df.merge(gdf.drop_duplicates("fname_lower"), on="fname_lower", how="left")
    n_exact_ci = int(exact_match["fname_raw"].notna().sum())
    n_exact_cs = int(img_df["fname"].isin(set(gdf["fname_raw"])).sum())
    if n_exact_ci >= len(img_df) * 0.5:
        merged = exact_match
        match_mode = "exact_filename" if n_exact_cs == n_exact_ci else "case_insensitive_filename"
    else:
        merged = img_df.merge(gdf.drop_duplicates("stem"), on="stem", how="left", suffixes=("", "_g"))
        match_mode = "filename_stem"

    unmatched = int(merged["fname_raw"].isna().sum())
    missing_grade = int((merged["fname_raw"].notna() & merged["dr_grade"].isna()).sum())
    ungradable = int((merged["gradable"] == 0).sum()) if grad_col is not None else 0
    valid_mask = merged["dr_grade"].notna().values
    if grad_col is not None:
        valid_mask = valid_mask & (merged["gradable"].fillna(1).values != 0)

    # Check if any CSV rows did not match an image on disk
    img_fnames_ci = set(img_df["fname_lower"])
    img_stems_set = {Path(x).stem for x in fnames}
    csv_unmatched = int(
        sum(
            (r.lower() not in img_fnames_ci) if "filename" in match_mode else (Path(r).stem not in img_stems_set)
            for r in gdf["fname_raw"]
        )
    )

    audit = {
        "dataset": "Messidor-2",
        "grades_file": grades_path.name,
        "filename_col": fn_col,
        "grade_col": gr_col,
        "gradable_col": grad_col,
        "match_mode": match_mode,
        "total_images": len(img_df),
        "total_pairs_patients": len(pairs),
        "md5_overlap_with_rfmid": int(scores["md5_overlap_with_rfmid"][0]),
        "camera_resolution_counts": pd.Series(img_df["camera_res"]).value_counts().to_dict(),
        "unmatched_images_no_csv_row": unmatched,
        "csv_rows_without_image": csv_unmatched,
        "matched_missing_dr_grade": missing_grade,
        "ungradable_images_excluded": ungradable,
        "evaluable_images": int(valid_mask.sum()),
        "evaluable_patients": int(merged.loc[valid_mask, "patient_id"].nunique()),
        "dr_grade_distribution": {
            str(int(k)): int(v) for k, v in merged.loc[valid_mask, "dr_grade"].value_counts().sort_index().items()
        },
        "target_caveat": (
            "Messidor-2 grades reflect Diabetic Retinopathy (DR) severity only; "
            "RFMiD screens for any retinal disease (46 classes). Therefore, Messidor-2 "
            "'negative' eyes (DR grade 0 or < 2) may still harbor non-DR retinal pathologies."
        ),
    }
    (out_dir / "external_messidor2_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    y_ref = (merged.loc[valid_mask, "dr_grade"].values >= 2).astype(int)
    y_any = (merged.loc[valid_mask, "dr_grade"].values >= 1).astype(int)
    pids = merged.loc[valid_mask, "patient_id"].values

    models_spec = [
        ("S0_frozen_qe", "screening", scores["probs_s0"][valid_mask], float(scores["thr_s0"][0]), True),
        ("S4_dann_ft", "screening", scores["probs_s4_ft"][valid_mask], float(scores["thr_s4_ft"][0]), True),
        ("S4_dann_qe_all3cams", "screening", scores["probs_s4_qe"][valid_mask], float(scores["thr_s4_qe"][0]), True),
        ("A4d_dinov2_retinal_patchcore_raw", "anomaly_raw", scores["a4d_raw"][valid_mask], float(scores["thr_a4d_raw"][0]), False),
        ("A4d_dinov2_retinal_patchcore_qadj", "anomaly_qadj", scores["a4d_qadj"][valid_mask], float(scores["thr_a4d_qadj"][0]), False),
    ]

    rows = []
    for target_name, y_t in [("primary_referable_DR_ge_2", y_ref), ("secondary_any_DR_ge_1", y_any)]:
        for mname, task, sc, thr, is_prob in models_spec:
            res = patient_cluster_bootstrap(y_t, sc, pids, thr, is_prob, n_boot=1000, seed=SEED)
            rows.append({"dataset": "Messidor-2", "target": target_name, "model": mname, "task": task, **res})

    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_dir / "external_messidor2_results.csv", index=False)

    # Paired patient-cluster bootstrap AUROC differences for each DANN model vs S0_frozen_qe
    diff_rows = []
    for target_name, y_t in [("primary_referable_DR_ge_2", y_ref), ("secondary_any_DR_ge_1", y_any)]:
        s0 = scores["probs_s0"][valid_mask]
        pat_to_idx = {}
        for i, pid in enumerate(pids):
            pat_to_idx.setdefault(pid, []).append(i)
        pos_pats = [np.array(idxs, dtype=int) for idxs in pat_to_idx.values() if any(y_t[i] == 1 for i in idxs)]
        neg_pats = [np.array(idxs, dtype=int) for idxs in pat_to_idx.values() if not any(y_t[i] == 1 for i in idxs)]

        for mname, s_new in [
            ("S4_dann_ft", scores["probs_s4_ft"][valid_mask]),
            ("S4_dann_qe_all3cams", scores["probs_s4_qe"][valid_mask]),
        ]:
            auc_new = float(roc_auc_score(y_t, s_new))
            auc_base = float(roc_auc_score(y_t, s0))
            rng = np.random.default_rng(SEED)
            diffs = []
            for _ in range(2000):
                sel_p = rng.integers(0, len(pos_pats), size=len(pos_pats))
                sel_n = rng.integers(0, len(neg_pats), size=len(neg_pats))
                idx = np.concatenate([pos_pats[i] for i in sel_p] + [neg_pats[i] for i in sel_n])
                yb = y_t[idx]
                if yb.min() == yb.max():
                    continue
                diffs.append(roc_auc_score(yb, s_new[idx]) - roc_auc_score(yb, s0[idx]))
            diffs = np.asarray(diffs)
            p_two = float(2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
            diff_rows.append({
                "dataset": "Messidor-2",
                "target": target_name,
                "comparison": f"{mname} - S0_frozen_qe",
                "n_images": int(len(y_t)),
                "n_patients": int(len(pat_to_idx)),
                "auroc_new": auc_new,
                "auroc_base": auc_base,
                "auroc_diff": auc_new - auc_base,
                "diff_lo": float(np.percentile(diffs, 2.5)),
                "diff_hi": float(np.percentile(diffs, 97.5)),
                "boot_p_two_sided": min(p_two, 1.0),
            })

    diff_df = pd.DataFrame(diff_rows)
    diff_df.to_csv(out_dir / "external_messidor2_paired_diff_ci.csv", index=False)

    print(json.dumps(audit, indent=2))
    print("\n=== External Validation: Messidor-2 ===")
    print(
        df_out[["target", "model", "n_images", "n_patients", "auroc", "ap", "sensitivity", "specificity", "ppv", "npv", "brier", "ece_10bin"]]
        .round(4)
        .to_string(index=False)
    )
    print("\n=== External Paired AUROC Differences (Patient Bootstrap) ===")
    print(diff_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
