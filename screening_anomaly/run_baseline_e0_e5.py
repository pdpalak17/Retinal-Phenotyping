"""Corrected E0-E5 baselines for supervised screening and normal-only anomaly detection.

Fixes applied relative to the original codebase:
1. Anomaly detection: every model, scaler, PCA, colour gain, harmonization step,
   quality regression, and z-score reference is fitted on NORMAL training images
   only (split == 'train' & Disease_Risk == 0, n = 394). AE early stopping and
   HybridAE width selection use NORMAL validation images (n = 132).
2. Screening & LOCO: imputation medians are computed from train only; LOCO fits
   all preprocessing strictly on training cameras (excluding the held-out camera)
   and tunes C and thresholds on validation images from the training cameras.
3. Evaluation: 95% target sensitivity fixed on validation; reports AUROC, AP,
   achieved sensitivity and achieved specificity with 95% image-level bootstrap
   CIs, overall and per-camera.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    BIOMARKERS,
    CV_FEATURE_NAMES,
    LOG_EPS,
    QUAL_COLS,
    SEED,
    VARIANTS,
    apply_colour_gains,
    build_quality_design,
    compute_colour_gains,
    compute_fov_masks,
    evaluate_binary_with_ci,
    find_threshold_for_sensitivity,
    harmonize_features,
    impute_from_fit,
    load_metadata_and_labels,
    load_variant_arrays,
    residualize_score,
    robust_z,
    robust_z_by_camera,
)

DETECTORS = ["conv_masked_mse", "conv_peak_err", "hybrid_recon_err", "pca_recon_err", "iso_forest", "knn_dist"]


def set_seed(seed: int = SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def extract_mobilenet_embeddings(rgb_img: np.ndarray, device: torch.device, batch_size: int = 64) -> np.ndarray:
    net = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT).to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    out = np.empty((len(rgb_img), 1280), dtype=np.float32)
    for s in range(0, len(rgb_img), batch_size):
        x = torch.from_numpy(rgb_img[s:s + batch_size]).permute(0, 3, 1, 2).float().to(device) / 255.0
        f = net.features((x - mean) / std).mean(dim=(2, 3))
        out[s:s + batch_size] = F.normalize(f, dim=1).cpu().numpy()
    return out


class ConvRetinalAE(nn.Module):
    def __init__(self, latent_dim: int = 128, input_size: int = 128):
        super().__init__()
        def down(i, o): return [nn.Conv2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.SiLU()]
        def up(i, o): return [nn.ConvTranspose2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.SiLU()]
        channels = [32, 64, 128, 256] + ([256] if input_size == 256 else [])
        enc, cin = [], 3
        for cout in channels:
            enc.extend(down(cin, cout))
            cin = cout
        self.enc = nn.Sequential(*enc)
        self.fc_enc = nn.Linear(256 * 8 * 8, latent_dim)
        self.fc_dec = nn.Linear(latent_dim, 256 * 8 * 8)
        dec, cin = [], channels[-1]
        for cout in reversed(channels[:-1]):
            dec.extend(up(cin, cout))
            cin = cout
        dec.extend([nn.ConvTranspose2d(cin, 3, 4, 2, 1), nn.Sigmoid()])
        self.dec = nn.Sequential(*dec)

    def encode(self, x):
        return self.fc_enc(self.enc(x).flatten(1))

    def forward(self, x):
        z = self.encode(x)
        return self.dec(self.fc_dec(z).view(-1, 256, 8, 8)), z


def ssim_map(a, b, win: int = 7):
    c1, c2, p = 0.01 ** 2, 0.03 ** 2, win // 2
    mu_a, mu_b = F.avg_pool2d(a, win, 1, p), F.avg_pool2d(b, win, 1, p)
    va = F.avg_pool2d(a * a, win, 1, p) - mu_a ** 2
    vb = F.avg_pool2d(b * b, win, 1, p) - mu_b ** 2
    cab = F.avg_pool2d(a * b, win, 1, p) - mu_a * mu_b
    return (((2 * mu_a * mu_b + c1) * (2 * cab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))).mean(1, keepdim=True)


def masked_recon_loss(pred, tgt, m):
    area = m.sum((1, 2, 3)).clamp_min(1.0)
    mse = (((pred - tgt) ** 2) * m).sum((1, 2, 3)) / (area * 3)
    l1 = ((pred - tgt).abs() * m).sum((1, 2, 3)) / (area * 3)
    ss = ((1 - ssim_map(pred, tgt)) * m).sum((1, 2, 3)) / area
    return (mse + 0.1 * l1 + 0.1 * ss).mean()


def train_conv_ae_normal(rgb_ae, masks, tr_norm_mask, va_norm_mask, device, epochs=25, batch_size=32, lr=1e-3,
                         patience=8, input_size=128):
    """Train ConvRetinalAE strictly on NORMAL training images; early-stop on NORMAL validation images."""
    tr_idx = np.where(tr_norm_mask)[0]
    va_idx = np.where(va_norm_mask)[0]
    model = ConvRetinalAE(input_size=input_size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, bad, best_state = float("inf"), 0, None
    g = torch.Generator().manual_seed(SEED)
    for ep in range(1, epochs + 1):
        if bad >= patience:
            break
        model.train()
        perm = tr_idx[torch.randperm(len(tr_idx), generator=g).numpy()]
        for s in range(0, len(perm), batch_size):
            idx = perm[s:s + batch_size]
            if len(idx) < 2:
                continue
            x = torch.from_numpy(rgb_ae[idx]).permute(0, 3, 1, 2).float().div(255.0).to(device)
            m = torch.from_numpy(masks[idx]).unsqueeze(1).float().to(device)
            fl = torch.rand(len(idx), device=device) < 0.5
            x, m = torch.where(fl.view(-1, 1, 1, 1), x.flip(3), x), torch.where(fl.view(-1, 1, 1, 1), m.flip(3), m)
            fl = torch.rand(len(idx), device=device) < 0.5
            x, m = torch.where(fl.view(-1, 1, 1, 1), x.flip(2), x), torch.where(fl.view(-1, 1, 1, 1), m.flip(2), m)
            opt.zero_grad()
            loss = masked_recon_loss(model(x)[0], x, m)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        model.eval()
        va_sum = 0.0
        with torch.no_grad():
            for s in range(0, len(va_idx), batch_size):
                idx = va_idx[s:s + batch_size]
                x = torch.from_numpy(rgb_ae[idx]).permute(0, 3, 1, 2).float().div(255.0).to(device)
                m = torch.from_numpy(masks[idx]).unsqueeze(1).float().to(device)
                va_sum += masked_recon_loss(model(x)[0], x, m).item() * len(idx)
        va_l = va_sum / max(len(va_idx), 1)
        if va_l < best - 1e-6:
            best, bad = va_l, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    n = len(rgb_ae)
    mse = np.empty(n, dtype=np.float32)
    peak = np.empty(n, dtype=np.float32)
    lat = np.empty((n, 128), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, n, batch_size):
            idx = np.arange(s, min(s + batch_size, n))
            x = torch.from_numpy(rgb_ae[idx]).permute(0, 3, 1, 2).float().div(255.0).to(device)
            m = torch.from_numpy(masks[idx]).unsqueeze(1).float().to(device)
            rec, z = model(x)
            err = ((rec - x) ** 2).mean(1)
            mm = m[:, 0]
            area = mm.sum((1, 2))
            mse[idx] = ((err * mm).sum((1, 2)) / area.clamp_min(1)).cpu().numpy()
            for j in range(len(idx)):
                e = err[j][mm[j] > 0]
                k = max(1, int(0.02 * e.numel()))
                peak[idx[j]] = e.topk(k).values.mean().item()
            lat[idx] = z.cpu().numpy()
    return mse, peak, lat


class HybridFeatureAE(nn.Module):
    def __init__(self, in_dim: int, latent_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Dropout(0.15),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.SiLU(), nn.Linear(128, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128), nn.BatchNorm1d(128), nn.SiLU(),
            nn.Linear(128, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Linear(256, in_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z


def train_hybrid_ae_normal(x, tr_norm_mask, va_norm_mask, dim, seed, device, epochs=60, batch_size=64):
    torch.manual_seed(seed)
    np.random.seed(seed)
    xt = torch.from_numpy(x)
    x_std = torch.from_numpy(x[tr_norm_mask].std(0) + 1e-8).to(device)
    xtr = xt[tr_norm_mask].to(device)
    xva = xt[va_norm_mask].to(device)
    model = HybridFeatureAE(x.shape[1], dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, bad, best_state = float("inf"), 0, None
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr), device=device)
        for s in range(0, len(perm), batch_size):
            b = xtr[perm[s:s + batch_size]]
            if len(b) < 2:
                continue
            opt.zero_grad()
            loss = F.mse_loss(model(b + 0.1 * x_std * torch.randn_like(b))[0], b)
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = F.mse_loss(model(xva)[0], xva).item()
        if vl < best - 1e-9:
            best, bad = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 15:
                break
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        rec = model(xva)[0].cpu().numpy()
    mu = x[tr_norm_mask].mean(0)
    r2 = 1.0 - ((x[va_norm_mask] - rec) ** 2).sum() / ((x[va_norm_mask] - mu) ** 2).sum()
    return model, float(r2)


def build_fused_normal(cv_feats, embs, conv_lat, cams, fit_norm_mask, tau=30.0):
    bio = cv_feats[:, 4:].astype(np.float64).copy()
    bio = impute_from_fit(bio, fit_norm_mask)
    for j, name in enumerate(BIOMARKERS):
        if name in LOG_EPS:
            bio[:, j] = np.log(np.maximum(bio[:, j], 0.0) + LOG_EPS[name])
    blocks = []
    for X in (bio, embs.astype(np.float64), conv_lat.astype(np.float64)):
        X = harmonize_features(X, cams, fit_norm_mask, tau)
        Xs = np.clip(StandardScaler().fit(X[fit_norm_mask]).transform(X), -5.0, 5.0) / np.sqrt(X.shape[1])
        blocks.append(Xs)
    return np.hstack(blocks).astype(np.float32)


def run_corrected_anomaly_variant(root: Path, cache_dir: Path, device: torch.device,
                                  label: str, variant_dir: str, resolution: str):
    """Run corrected (normal-train-only) anomaly baseline for one preprocessing variant."""
    meta = load_metadata_and_labels(root)
    splits = meta["split"].values
    y = meta["Disease_Risk"].values.astype(int)
    tr_norm = (splits == "train") & (y == 0)
    va_norm = (splits == "val") & (y == 0)
    va_mask = splits == "val"
    te_mask = splits == "test"

    rgb_ae, rgb_emb, cv_feats, cams = load_variant_arrays(root, variant_dir, resolution)
    masks_ae = compute_fov_masks(rgb_ae)
    gains = compute_colour_gains(rgb_ae, masks_ae, cams, tr_norm, tau=30.0)
    rgb_ae_h = apply_colour_gains(rgb_ae, masks_ae, cams, gains)

    # Normal-train-only colour gains applied before MobileNetV2 embedding extraction
    emb_cache = cache_dir / f"{label}_norm_mobilenet_embs.npy"
    if emb_cache.exists():
        embs = np.load(emb_cache)
    else:
        masks_emb = compute_fov_masks(rgb_emb)
        rgb_emb_h = apply_colour_gains(rgb_emb, masks_emb, cams, gains)
        bs = 16 if resolution == "high" else 64
        embs = extract_mobilenet_embeddings(rgb_emb_h, device, batch_size=bs)
        np.save(emb_cache, embs)

    # Train ConvRetinalAE on normal train only
    bs_ae = 16 if resolution == "high" else 32
    in_sz = 256 if resolution == "high" else 128
    conv_mse, conv_peak, conv_lat = train_conv_ae_normal(
        rgb_ae_h, masks_ae, tr_norm, va_norm, device,
        epochs=25, batch_size=bs_ae, patience=8, input_size=in_sz
    )

    # Hybrid AE width sweep + PCA baseline fitted strictly on normal train
    x = build_fused_normal(cv_feats, embs, conv_lat, cams, tr_norm, tau=30.0)
    sweep = []
    models_map = {}
    for d in (8, 16, 32):
        r2s = []
        for s in range(3):
            mdl, r2 = train_hybrid_ae_normal(x, tr_norm, va_norm, d, SEED + s, device, epochs=60)
            models_map[(d, SEED + s)] = mdl
            r2s.append(r2)
        p = PCA(d, random_state=SEED).fit(x[tr_norm])
        r2_pca = 1.0 - ((x[va_norm] - p.inverse_transform(p.transform(x[va_norm]))) ** 2).sum() / (
            (x[va_norm] - x[tr_norm].mean(0)) ** 2
        ).sum()
        sweep.append({"dim": d, "ae_r2": float(np.mean(r2s)), "pca_r2": float(r2_pca)})
    sw_df = pd.DataFrame(sweep)
    best_r2 = sw_df["ae_r2"].max()
    dim = int(sw_df[sw_df["ae_r2"] >= best_r2 - 0.01]["dim"].min())
    row = sw_df[sw_df["dim"] == dim].iloc[0]
    latent_kind = "ae" if row["ae_r2"] >= row["pca_r2"] + 0.01 else "pca"

    ens_err, ens_lat = [], []
    with torch.no_grad():
        xt = torch.from_numpy(x).to(device)
        for s in range(3):
            mdl = models_map[(dim, SEED + s)].eval()
            rec, z = mdl(xt)
            ens_err.append(np.log(np.maximum(((rec - xt) ** 2).mean(1).cpu().numpy(), 1e-12)))
            ens_lat.append(z.cpu().numpy())
    hybrid_err = np.exp(np.mean(ens_err, axis=0))
    pca_fit = PCA(dim, random_state=SEED).fit(x[tr_norm])
    z_pca = pca_fit.transform(x)
    pca_err = ((x - pca_fit.inverse_transform(z_pca)) ** 2).mean(1)
    z_lat = ens_lat[0] if latent_kind == "ae" else z_pca

    # Latent-space anomaly detectors fitted strictly on normal train
    zn = (z_lat - z_lat[tr_norm].mean(0)) / np.sqrt(z_lat[tr_norm].var(0).sum() / z_lat.shape[1] + 1e-12)
    iso = IsolationForest(n_estimators=300, random_state=SEED).fit(zn[tr_norm])
    iso_score = -iso.decision_function(zn)
    nn_fit = NearestNeighbors(n_neighbors=11).fit(zn[tr_norm])
    dists, _ = nn_fit.kneighbors(zn)
    knn_score = np.where(tr_norm, dists[:, 1:].mean(1), dists[:, :10].mean(1))

    raw_map = {
        "conv_masked_mse": conv_mse,
        "conv_peak_err": conv_peak,
        "hybrid_recon_err": hybrid_err,
        "pca_recon_err": pca_err,
        "iso_forest": iso_score,
        "knn_dist": knn_score,
    }
    rz_map = {}
    for name, vals in raw_map.items():
        v = np.log(np.maximum(vals, 1e-12)) if name != "iso_forest" else vals.astype(np.float64)
        rz_map[name] = robust_z_by_camera(v, cams, tr_norm, tau=0.0)
    raw_comb = np.mean([rz_map[n] for n in DETECTORS], axis=0)

    df_cv = pd.DataFrame(cv_feats, columns=CV_FEATURE_NAMES)
    Q = build_quality_design(df_cv, cams, tr_norm)
    adj = residualize_score(raw_comb, Q, tr_norm, alpha=10.0)
    qadj_comb = robust_z(adj, adj[tr_norm])

    # Read old (all-train-fitted) AUROCs for comparison
    old_base = root / "rfmid_outputs" / variant_dir / "opt" if variant_dir else root / "rfmid_outputs" / "opt"
    old_df = pd.read_csv(old_base / "posthoc_headline_auroc.csv")
    old_test = old_df[old_df.split == "test"].set_index("score")
    old_raw = float(old_test.loc["combined_anomaly_rz", "auroc"])
    old_qadj = float(old_test.loc["combined_anomaly_qadj", "auroc"])

    rows, per_cam_rows = [], []
    for score_kind, sc in [("raw", raw_comb), ("quality_adjusted", qadj_comb)]:
        thr, val_sens, val_spec = find_threshold_for_sensitivity(y[va_mask], sc[va_mask], target_sens=0.95)
        val_auc = float(roc_auc_score(y[va_mask], sc[va_mask]))
        res_te = evaluate_binary_with_ci(y[te_mask], sc[te_mask], thr, n_boot=1000, seed=SEED)
        rows.append({
            "experiment": label,
            "score_type": score_kind,
            "old_test_auroc": old_raw if score_kind == "raw" else old_qadj,
            "val_auroc": val_auc,
            "val_sens_at_thr": val_sens,
            "val_spec_at_thr": val_spec,
            **res_te,
        })
        for cam in sorted(np.unique(cams)):
            cm = te_mask & (cams == cam)
            res_c = evaluate_binary_with_ci(y[cm], sc[cm], thr, n_boot=1000, seed=SEED)
            per_cam_rows.append({
                "experiment": label,
                "score_type": score_kind,
                "camera": cam,
                **res_c,
            })

    return rows, per_cam_rows, {"experiment": label, "latent_kind": latent_kind, "dim": dim}


# ============================================================ Screening + LOCO
def make_lr(C: float):
    return LogisticRegression(C=C, max_iter=3000, class_weight="balanced", random_state=SEED)


def tune_lr_on_val(Xtr, ytr, Xva, yva):
    best_auc, best_C, best_m = -1.0, 0.1, None
    for C in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0):
        m = make_lr(C).fit(Xtr, ytr)
        auc = roc_auc_score(yva, m.predict_proba(Xva)[:, 1])
        if auc > best_auc:
            best_auc, best_C, best_m = auc, C, m
    return best_m, best_C, float(best_auc)


def extract_raw_mobilenet(root: Path, cache_dir: Path, label: str, variant_dir: str, resolution: str,
                          device: torch.device) -> np.ndarray:
    """Raw (no cross-image colour gain) MobileNetV2 embeddings so LOCO has zero held-out camera leakage."""
    emb_p = cache_dir / f"{label}_raw_mobilenet_embs.npy"
    if emb_p.exists():
        return np.load(emb_p)
    _, rgb_emb, _, _ = load_variant_arrays(root, variant_dir, resolution)
    bs = 16 if resolution == "high" else 64
    embs = extract_mobilenet_embeddings(rgb_emb, device, batch_size=bs)
    np.save(emb_p, embs)
    return embs


def run_corrected_screening_variant(root: Path, cache_dir: Path, device: torch.device,
                                    label: str, variant_dir: str, resolution: str):
    """Run corrected screening & leak-free LOCO for one preprocessing variant."""
    meta = load_metadata_and_labels(root)
    splits = meta["split"].values
    y = meta["Disease_Risk"].values.astype(int)
    tr, va, te = splits == "train", splits == "val", splits == "test"

    _, _, cv_feats, cams = load_variant_arrays(root, variant_dir, resolution)
    df_cv = pd.DataFrame(cv_feats, columns=CV_FEATURE_NAMES)
    Q_raw = df_cv[QUAL_COLS].values.astype(np.float64)
    # Use precomputed label-free train-only-gained MobileNetV2 embeddings for standard screening,
    # and raw embeddings (without held-out camera gains) for leak-free LOCO.
    base = root / "rfmid_outputs" / variant_dir if variant_dir else root / "rfmid_outputs"
    emb_screen = np.load(base / "mobilenetv2_embs.npy").astype(np.float64)
    emb_raw = extract_raw_mobilenet(root, cache_dir, label, variant_dir, resolution, device).astype(np.float64)

    # Standard split features (all preprocessing strictly on `tr`)
    Q_imp = impute_from_fit(Q_raw, tr)
    Q_sc = StandardScaler().fit(Q_imp[tr]).transform(Q_imp)
    E_sc = StandardScaler().fit(emb_screen[tr]).transform(emb_screen)
    E_pca = PCA(64, random_state=SEED).fit(E_sc[tr]).transform(E_sc)
    cam_cats = sorted(np.unique(cams))
    C_oh = np.column_stack([(cams == c).astype(np.float64) for c in cam_cats])

    feat_sets = {
        "quality": Q_sc,
        "emb": E_pca,
        "quality+emb": np.hstack([Q_sc, E_pca]),
        "camera+quality+emb": np.hstack([C_oh, Q_sc, E_pca]),
    }

    cand_rows = []
    fitted = {}
    for fname, X in feat_sets.items():
        m_lr, best_C, val_auc_lr = tune_lr_on_val(X[tr], y[tr], X[va], y[va])
        s_va_lr = m_lr.predict_proba(X[va])[:, 1]
        s_te_lr = m_lr.predict_proba(X[te])[:, 1]
        cand_rows.append({"experiment": label, "features": fname, "model": f"lr(C={best_C})", "val_auroc": val_auc_lr})
        fitted[(fname, f"lr(C={best_C})")] = (s_va_lr, s_te_lr)

        m_gbm = HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.06, max_iter=200, l2_regularization=1.0,
            class_weight="balanced", random_state=SEED
        ).fit(X[tr], y[tr])
        s_va_g = m_gbm.predict_proba(X[va])[:, 1]
        s_te_g = m_gbm.predict_proba(X[te])[:, 1]
        cand_rows.append({
            "experiment": label, "features": fname, "model": "gbm",
            "val_auroc": float(roc_auc_score(y[va], s_va_g)),
        })
        fitted[(fname, "gbm")] = (s_va_g, s_te_g)

    cand_df = pd.DataFrame(cand_rows).sort_values("val_auroc", ascending=False)
    best = cand_df.iloc[0]
    s_va_b, s_te_b = fitted[(best["features"], best["model"])]
    thr, val_sens, val_spec = find_threshold_for_sensitivity(y[va], s_va_b, target_sens=0.95)
    te_res = evaluate_binary_with_ci(y[te], s_te_b, thr, n_boot=1000, seed=SEED)

    summary_row = {
        "experiment": label,
        "selected_features": best["features"],
        "selected_model": best["model"],
        "val_auroc": float(best["val_auroc"]),
        "val_sens_at_thr": val_sens,
        "val_spec_at_thr": val_spec,
        **te_res,
    }
    per_cam_rows = []
    for cam in cam_cats:
        cm = te & (cams == cam)
        res_c = evaluate_binary_with_ci(y[cm], s_te_b[cams[te] == cam], thr, n_boot=1000, seed=SEED)
        per_cam_rows.append({"experiment": label, "camera": cam, **res_c})

    # Leak-free LOCO: preprocessing + tuning + threshold strictly on non-held cameras
    loco_rows = []
    for held in cam_cats:
        tr_loco = tr & (cams != held)
        va_loco = va & (cams != held)
        te_loco = te & (cams == held)

        Ql = impute_from_fit(Q_raw, tr_loco)
        Ql = StandardScaler().fit(Ql[tr_loco]).transform(Ql)
        El = StandardScaler().fit(emb_raw[tr_loco]).transform(emb_raw)
        El = PCA(64, random_state=SEED).fit(El[tr_loco]).transform(El)

        for fname, Xl in [("quality", Ql), ("emb", El), ("quality+emb", np.hstack([Ql, El]))]:
            m_l, c_l, val_auc_l = tune_lr_on_val(Xl[tr_loco], y[tr_loco], Xl[va_loco], y[va_loco])
            s_va_l = m_l.predict_proba(Xl[va_loco])[:, 1]
            s_te_l = m_l.predict_proba(Xl[te_loco])[:, 1]
            thr_l, vs_l, vsp_l = find_threshold_for_sensitivity(y[va_loco], s_va_l, target_sens=0.95)
            res_l = evaluate_binary_with_ci(y[te_loco], s_te_l, thr_l, n_boot=1000, seed=SEED)
            loco_rows.append({
                "experiment": label,
                "held_out_camera": held,
                "features": fname,
                "tuned_C": c_l,
                "val_train_cams_auroc": val_auc_l,
                "val_train_cams_sens": vs_l,
                "val_train_cams_spec": vsp_l,
                **res_l,
            })

    return summary_row, per_cam_rows, loco_rows, cand_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="screening_anomaly/results")
    args = ap.parse_args()

    set_seed(SEED)
    root = Path(args.root).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(__file__).resolve().parent / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running corrected E0-E5 baselines on device={device}", flush=True)

    anom_all, anom_cam, anom_meta = [], [], []
    scr_all, scr_cam, loco_all, scr_cands = [], [], [], []

    for label, preproc, res_mode, vdir in VARIANTS:
        print(f"=== {label} ({preproc}, {res_mode}) ===", flush=True)
        ar, ac, am = run_corrected_anomaly_variant(root, cache_dir, device, label, vdir, res_mode)
        anom_all.extend(ar)
        anom_cam.extend(ac)
        anom_meta.append(am)
        print("  Anomaly:", [(r["score_type"], round(r["old_test_auroc"], 3), "->", round(r["auroc"], 3),
                              "spec@95:", round(r["specificity"], 3)) for r in ar], flush=True)

        sr, sc, lr, cr = run_corrected_screening_variant(root, cache_dir, device, label, vdir, res_mode)
        scr_all.append(sr)
        scr_cam.extend(sc)
        loco_all.extend(lr)
        scr_cands.extend(cr)
        loco_qe = [r["auroc"] for r in lr if r["features"] == "quality+emb"]
        print(f"  Screening: best={sr['selected_features']} ({sr['selected_model']}) "
              f"test_auroc={sr['auroc']:.3f} sens={sr['sensitivity']:.3f} spec={sr['specificity']:.3f} "
              f"LOCO_mean(q+e)={np.mean(loco_qe):.3f}", flush=True)

    pd.DataFrame(anom_all).to_csv(out_dir / "baseline_e0_e5_anomaly.csv", index=False)
    pd.DataFrame(anom_cam).to_csv(out_dir / "baseline_e0_e5_anomaly_per_camera.csv", index=False)
    pd.DataFrame(scr_all).to_csv(out_dir / "baseline_e0_e5_screening.csv", index=False)
    pd.DataFrame(scr_cam).to_csv(out_dir / "baseline_e0_e5_screening_per_camera.csv", index=False)
    pd.DataFrame(loco_all).to_csv(out_dir / "baseline_e0_e5_loco.csv", index=False)
    pd.DataFrame(scr_cands).to_csv(out_dir / "baseline_e0_e5_screening_candidates.csv", index=False)

    # Summarize LOCO mean across cameras per (experiment, features)
    loco_df = pd.DataFrame(loco_all)
    loco_mean = loco_df.groupby(["experiment", "features"], as_index=False).agg(
        mean_auroc=("auroc", "mean"),
        mean_ap=("ap", "mean"),
        mean_sensitivity=("sensitivity", "mean"),
        mean_specificity=("specificity", "mean"),
    )
    loco_mean.to_csv(out_dir / "baseline_e0_e5_loco_mean.csv", index=False)

    meta_out = {
        "note": "No patient IDs exist in RFMiD; splits cannot be verified at patient level and all 95% CIs are stratified image-level bootstrap intervals (n_boot=1000).",
        "anomaly_fit_rule": "normal training images only (split=='train' & Disease_Risk==0, n=394); AE early stop / width selection on normal val images (n=132)",
        "target_sensitivity": 0.95,
        "anomaly_models": anom_meta,
    }
    (out_dir / "baseline_e0_e5_metadata.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    print("Saved corrected E0-E5 baseline outputs to", out_dir, flush=True)


if __name__ == "__main__":
    main()
