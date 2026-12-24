"""Shared utilities for leak-free retinal screening and anomaly detection on RFMiD.

Design invariants:
- No patient IDs exist in RFMiD; all bootstrap CIs are stratified image-level.
- Outputs contain aggregate metrics and figures only (no image_id, filename, path, or md5).
- No clustering or multi-disease labels enter this module.
- Imputation, scaling, harmonization, quality regression, and anomaly fitting use
  training rows only (normal training rows only for anomaly detection).
"""
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

SEED = 42

CV_FEATURE_NAMES = [
    "orig_w", "orig_h", "orig_aspect", "fov_coverage",
    "r_mean", "g_mean", "b_mean", "r_std", "g_std", "b_std",
    "lab_l_mean", "lab_a_mean", "lab_b_mean", "red_green_ratio", "yellow_index",
    "laplacian_var", "sobel_energy", "dark_frac",
    "clahe_std", "tophat_mean", "tophat_p99", "blackhat_mean", "blackhat_p99",
]
BIOMARKERS = CV_FEATURE_NAMES[4:]  # 19 retinal biomarkers (no image geometry)
QUAL_COLS = [
    "laplacian_var", "sobel_energy", "tophat_mean", "tophat_p99",
    "blackhat_mean", "blackhat_p99", "clahe_std", "dark_frac", "fov_coverage",
    "lab_l_mean", "lab_a_mean", "lab_b_mean", "r_mean", "g_mean", "b_mean",
    "r_std", "g_std", "b_std", "red_green_ratio", "yellow_index",
]
QUALITY_COLS = [
    "laplacian_var", "sobel_energy", "dark_frac", "fov_coverage", "g_mean",
    "lab_l_mean", "clahe_std", "tophat_mean", "blackhat_mean", "red_green_ratio",
]
LOG_EPS = {
    "laplacian_var": 1.0, "sobel_energy": 1.0, "dark_frac": 1e-3,
    "tophat_mean": 1e-3, "tophat_p99": 1e-3, "blackhat_mean": 1e-3, "blackhat_p99": 1e-3,
}

VARIANTS = [
    ("E0", "v1", "standard", ""),
    ("E1", "e1", "standard", "e1"),
    ("E2", "e2", "standard", "e2_maskpad"),
    ("E3", "e3", "standard", "e3"),
    ("E4", "v2", "standard", "v2_maskpad"),
    ("E5", "v2", "high", "v2_maskpad_high"),
]


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_records(root: Path):
    """Discover and MD5-deduplicate RFMiD images in official split order."""
    sources = {
        "A": root / "Dataset1" / "A. RFMiD_All_Classes_Dataset" / "1. Original Images",
        "B": root / "B. RFMiD_Challenge_Dataset" / "B. RFMiD_Challenge_Dataset" / "1. Original Images",
    }
    split_map = {"a. Training Set": "train", "b. Validation Set": "val", "c. Testing Set": "test"}
    by_key = {}
    for src, base in sources.items():
        if not base.is_dir():
            raise FileNotFoundError(f"Missing image directory: {base}")
        for folder, split in split_map.items():
            for fname in sorted(os.listdir(base / folder)):
                if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                    continue
                fpath = base / folder / fname
                img_id = int(os.path.splitext(fname)[0])
                digest = _md5(fpath)
                key = (split, img_id)
                if key not in by_key:
                    by_key[key] = {"split": split, "image_id": img_id, "path": str(fpath), "md5": digest}
                elif by_key[key]["md5"] != digest:
                    by_key[(split, f"{img_id}_{src}")] = {
                        "split": split, "image_id": img_id, "path": str(fpath), "md5": digest
                    }
    order = {"train": 0, "val": 1, "test": 2}
    return sorted(by_key.values(), key=lambda r: (order[r["split"]], r["image_id"]))


def load_manifest_records(root: Path):
    """Load manifest records (resolving local root paths) or discover from disk."""
    man_p = root / "rfmid_outputs" / "records_manifest.json"
    if man_p.exists():
        recs = json.loads(man_p.read_text(encoding="utf-8"))["records"]
        out = []
        for r in recs:
            p = Path(r["path"])
            if not p.exists():
                rel = str(r["path"]).split("PENDRIVE\\", 1)[-1].split("PENDRIVE/", 1)[-1]
                p = root / rel.replace("\\", "/")
            out.append({"split": r["split"], "image_id": int(r["image_id"]), "path": str(p)})
        return out
    return discover_records(root)


def load_metadata_and_labels(root: Path):
    """Return in-memory DataFrame aligned to manifest order with ONLY split and Disease_Risk.
    image_id is used solely for alignment and immediately dropped before returning."""
    recs = load_manifest_records(root)
    df_rec = pd.DataFrame([{"split": r["split"], "image_id": r["image_id"]} for r in recs])
    parts = []
    for split, fn in (("train", "train_labels.csv"), ("val", "val_labels.csv"), ("test", "test_labels.csv")):
        d = pd.read_csv(root / fn, encoding="utf-8-sig")
        d.columns = [c.strip() for c in d.columns]
        d = d[["ID", "Disease_Risk"]].rename(columns={"ID": "image_id"})
        d["split"] = split
        parts.append(d)
    lab = pd.concat(parts, ignore_index=True)
    merged = df_rec.merge(lab, on=["split", "image_id"], how="left")
    assert len(merged) == len(df_rec) and merged["Disease_Risk"].isna().sum() == 0
    return merged[["split", "Disease_Risk"]].copy()


def load_variant_arrays(root: Path, variant_dir: str, resolution: str):
    """Load preprocessed image cache and CV biomarkers for a given E0-E5 variant."""
    base = root / "rfmid_outputs" / variant_dir if variant_dir else root / "rfmid_outputs"
    cache_name = "rfmid_preprocessed_cache.npz" if not variant_dir else f"rfmid_preprocessed_cache_{variant_dir}.npz"
    cache_p = base / cache_name
    if not cache_p.exists():
        raise FileNotFoundError(f"Missing cache {cache_p}")
    d = np.load(cache_p)
    ae_key, emb_key = ("rgb_256", "rgb_384") if resolution == "high" else ("rgb_128", "rgb_224")
    cv_feats = d["cv_feats"].astype(np.float32)
    cams = np.array([f"{int(w)}x{int(h)}" for w, h in cv_feats[:, :2]])
    return d[ae_key], d[emb_key], cv_feats, cams


def compute_fov_masks(rgb: np.ndarray) -> np.ndarray:
    """Convex-hull FOV mask eroded by 2 px."""
    out = np.zeros(rgb.shape[:3], np.uint8)
    k = np.ones((5, 5), np.uint8)
    for i, im in enumerate(rgb):
        g = cv2.morphologyEx((im.max(axis=2) > 8).astype(np.uint8), cv2.MORPH_CLOSE, k)
        cnts, _ = cv2.findContours(g, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        m = np.zeros(g.shape, np.uint8)
        if cnts:
            cv2.fillConvexPoly(m, cv2.convexHull(max(cnts, key=cv2.contourArea)), 1)
        else:
            m[:] = 1
        out[i] = cv2.erode(m, k)
    return out


def compute_colour_gains(rgb: np.ndarray, masks: np.ndarray, cams: np.ndarray, fit_mask: np.ndarray, tau: float = 30.0):
    """Per-camera RGB colour gains fitted strictly on `fit_mask`."""
    def mean_rgb(sel):
        px = rgb[sel][masks[sel] > 0]
        return px.reshape(-1, 3).mean(0) if len(px) else np.ones(3, dtype=np.float64)

    glob = mean_rgb(fit_mask)
    gains = {}
    for c in np.unique(cams):
        f = (cams == c) & fit_mask
        n = int(f.sum())
        w = n / (n + tau)
        gains[c] = w * (glob / np.maximum(mean_rgb(f), 1e-3)) + (1.0 - w) if n else np.ones(3, dtype=np.float64)
    return gains


def apply_colour_gains(rgb: np.ndarray, masks: np.ndarray, cams: np.ndarray, gains: dict) -> np.ndarray:
    out = rgb.copy()
    for c, g in gains.items():
        idx = np.where(cams == c)[0]
        for s in range(0, len(idx), 256):
            j = idx[s:s + 256]
            x = rgb[j].astype(np.float32) * g.astype(np.float32)[None, None, None, :]
            out[j] = (np.clip(x, 0, 255) * masks[j][..., None]).astype(np.uint8)
    return out


def impute_from_fit(X: np.ndarray, fit_mask: np.ndarray) -> np.ndarray:
    """Impute NaNs/infs using column medians computed strictly on `fit_mask`."""
    X = np.asarray(X, dtype=np.float64).copy()
    med = np.nanmedian(X[fit_mask], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    bad = ~np.isfinite(X)
    if bad.any():
        r_idx, c_idx = np.where(bad)
        X[r_idx, c_idx] = med[c_idx]
    return X


def harmonize_features(X: np.ndarray, cams: np.ndarray, fit_mask: np.ndarray, tau: float = 30.0) -> np.ndarray:
    """Per-camera mean/std matching with shrinkage toward global `fit_mask` statistics.
    Unseen cameras (e.g. held-out camera in LOCO) fall back cleanly to global fit_mask stats."""
    X = np.asarray(X, dtype=np.float64).copy()
    mu_g = X[fit_mask].mean(0)
    sd_g = X[fit_mask].std(0) + 1e-6
    for c in np.unique(cams):
        m = cams == c
        f = m & fit_mask
        n = int(f.sum())
        if n == 0:
            continue
        w = n / (n + tau)
        mu = w * X[f].mean(0) + (1.0 - w) * mu_g
        sd = w * (X[f].std(0) + 1e-6) + (1.0 - w) * sd_g
        X[m] = (X[m] - mu) / sd * sd_g + mu_g
    return X


def build_quality_design(df_cv: pd.DataFrame, cams: np.ndarray, fit_mask: np.ndarray,
                         cam_categories=None) -> np.ndarray:
    """Quality + camera design matrix fitted strictly on `fit_mask`."""
    q_arr = np.column_stack([
        np.log(np.maximum(df_cv[c].values, 0.0) + LOG_EPS[c]) if c in LOG_EPS else df_cv[c].values
        for c in QUALITY_COLS
    ])
    q_arr = impute_from_fit(q_arr, fit_mask)
    cats = cam_categories if cam_categories is not None else sorted(np.unique(cams[fit_mask]))
    dummies = np.column_stack([(cams == c).astype(np.float64) for c in cats])
    design = np.hstack([q_arr, dummies])
    scaler = StandardScaler().fit(design[fit_mask])
    return scaler.transform(design)


def residualize_score(score: np.ndarray, Q: np.ndarray, fit_mask: np.ndarray, alpha: float = 10.0) -> np.ndarray:
    """Remove score variance explained by quality + camera covariates (Ridge fit on `fit_mask` only)."""
    reg = Ridge(alpha=alpha).fit(Q[fit_mask], score[fit_mask])
    return score - reg.predict(Q)


def robust_z(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    med = np.median(ref)
    mad = 1.4826 * np.median(np.abs(ref - med))
    if mad < 1e-12:
        mad = np.std(ref) + 1e-12
    return (x - med) / mad


def robust_z_by_camera(x: np.ndarray, cams: np.ndarray, fit_mask: np.ndarray, tau: float = 0.0) -> np.ndarray:
    """Per-camera robust z-score using `fit_mask` rows of that camera only (with optional shrinkage tau)."""
    out = np.empty_like(x, dtype=np.float64)
    g_ref = x[fit_mask]
    g_med = np.median(g_ref)
    g_mad = 1.4826 * np.median(np.abs(g_ref - g_med))
    if g_mad < 1e-12:
        g_mad = np.std(g_ref) + 1e-12
    for c in np.unique(cams):
        m = cams == c
        ref = x[m & fit_mask]
        if len(ref) < 10:
            out[m] = (x[m] - g_med) / g_mad
        else:
            med = np.median(ref)
            mad = 1.4826 * np.median(np.abs(ref - med))
            if mad < 1e-12:
                mad = np.std(ref) + 1e-12
            if tau > 0:
                w = len(ref) / (len(ref) + tau)
                med = w * med + (1.0 - w) * g_med
                mad = w * mad + (1.0 - w) * g_mad
            out[m] = (x[m] - med) / mad
    return out


def find_threshold_for_sensitivity(y_val: np.ndarray, score_val: np.ndarray, target_sens: float = 0.95):
    """Select the highest threshold on `val` achieving sensitivity >= target_sens."""
    y_val = np.asarray(y_val, dtype=int)
    score_val = np.asarray(score_val, dtype=np.float64)
    pos_scores = np.sort(score_val[y_val == 1])
    # Number of positives we must detect to reach >= target_sens
    n_pos = len(pos_scores)
    max_fn = int(np.floor((1.0 - target_sens) * n_pos + 1e-12))
    # Threshold at pos_scores[max_fn] guarantees at most max_fn false negatives (>= target_sens)
    cand_thresholds = np.unique(score_val)
    best_thr = float(cand_thresholds.min())
    best_spec = -1.0
    for thr in cand_thresholds[::-1]:
        pred = score_val >= thr
        tp = int((pred & (y_val == 1)).sum())
        sens = tp / max(n_pos, 1)
        if sens + 1e-12 >= target_sens:
            tn = int((~pred & (y_val == 0)).sum())
            spec = tn / max(int((y_val == 0).sum()), 1)
            if spec > best_spec:
                best_spec = spec
                best_thr = float(thr)
            break  # cand_thresholds is descending; first (highest) thr meeting target_sens maximizes spec
    pred = score_val >= best_thr
    val_sens = float((pred & (y_val == 1)).sum() / max(n_pos, 1))
    val_spec = float((~pred & (y_val == 0)).sum() / max(int((y_val == 0).sum()), 1))
    return best_thr, val_sens, val_spec


def evaluate_binary_with_ci(y: np.ndarray, score: np.ndarray, threshold: float,
                            n_boot: int = 1000, seed: int = SEED) -> dict:
    """Compute AUROC, AP, sensitivity, and specificity with 95% stratified image-level bootstrap CIs."""
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=np.float64)
    n = len(y)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos < 2 or n_neg < 2:
        return {
            "n": n, "n_pos": n_pos, "n_neg": n_neg, "prevalence": float(y.mean()) if n else np.nan,
            "auroc": np.nan, "auroc_lo": np.nan, "auroc_hi": np.nan,
            "ap": np.nan, "ap_lo": np.nan, "ap_hi": np.nan,
            "sensitivity": np.nan, "sens_lo": np.nan, "sens_hi": np.nan,
            "specificity": np.nan, "spec_lo": np.nan, "spec_hi": np.nan,
        }
    auroc = float(roc_auc_score(y, score))
    ap = float(average_precision_score(y, score))
    pred = score >= threshold
    sens = float((pred & (y == 1)).sum() / n_pos)
    spec = float((~pred & (y == 0)).sum() / n_neg)

    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    b_auc, b_ap, b_sens, b_spec = [], [], [], []
    for _ in range(n_boot):
        ip = rng.choice(pos_idx, size=n_pos, replace=True)
        ine = rng.choice(neg_idx, size=n_neg, replace=True)
        idx = np.concatenate([ip, ine])
        yb, sb = y[idx], score[idx]
        pb = sb >= threshold
        b_auc.append(roc_auc_score(yb, sb))
        b_ap.append(average_precision_score(yb, sb))
        b_sens.append((pb & (yb == 1)).sum() / n_pos)
        b_spec.append((~pb & (yb == 0)).sum() / n_neg)

    return {
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "prevalence": float(n_pos / n),
        "threshold": float(threshold),
        "auroc": auroc,
        "auroc_lo": float(np.percentile(b_auc, 2.5)),
        "auroc_hi": float(np.percentile(b_auc, 97.5)),
        "ap": ap,
        "ap_lo": float(np.percentile(b_ap, 2.5)),
        "ap_hi": float(np.percentile(b_ap, 97.5)),
        "sensitivity": sens,
        "sens_lo": float(np.percentile(b_sens, 2.5)),
        "sens_hi": float(np.percentile(b_sens, 97.5)),
        "specificity": spec,
        "spec_lo": float(np.percentile(b_spec, 2.5)),
        "spec_hi": float(np.percentile(b_spec, 97.5)),
    }
