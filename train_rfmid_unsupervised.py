"""
Unsupervised Computer Vision & ML pipeline for RFMiD  --  OPTIMIZED
=====================================================================
Rewrite of train_rfmid_unsupervised.py for the combined paper
("supervised retinal screening + unsupervised audit of dataset shortcuts").

Design rules (from RFMiD_Tasks_and_Targets.docx, section 5) enforced in code
  * Every design choice (harmonisation, latent type/width, k, detector set)
    is made from LABEL-FREE diagnostics only.
  * Labels are read exactly once, at the very end, AFTER predictions and the
    report are frozen on disk (function posthoc_label_audit). No label ever
    flows back into a model, a threshold or a choice of k.
  * All detector variants are written out, not only the best one.
  * Camera-stratified / within-camera numbers are reported next to every
    headline figure.

Pipeline
  1  dataset discovery + MD5 de-duplication (cached manifest)
  2  OpenCV fundus ROI crop + 23 biomarkers (cached)
  3  FOV masks, per-camera colour-gain harmonisation (shrinkage, train stats)
  4  MobileNetV2 embeddings (cached)
  5  ConvRetinalAE: FOV-masked MSE+L1+SSIM loss, flip aug, early stop, resumable
  6  HybridFeatureAE: width sweep vs PCA baseline, seed ensemble
  7  clustering: composite label-free k selection, stability, camera NMI
  8  six anomaly detectors -> per-camera robust z -> combined + quality-adjusted
  9  figures, CSV, JSON report; optional post-hoc label audit
"""

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TEMP", "/tmp"), "mpl_cache"))

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge
from sklearn.manifold import TSNE
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
                             normalized_mutual_info_score, roc_auc_score, roc_curve, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

SEED = 42
T_START = time.time()

CV_FEATURE_NAMES = [
    "orig_w", "orig_h", "orig_aspect", "fov_coverage",
    "r_mean", "g_mean", "b_mean", "r_std", "g_std", "b_std",
    "lab_l_mean", "lab_a_mean", "lab_b_mean", "red_green_ratio", "yellow_index",
    "laplacian_var", "sobel_energy", "dark_frac",
    "clahe_std", "tophat_mean", "tophat_p99", "blackhat_mean", "blackhat_p99",
]
BIOMARKERS = CV_FEATURE_NAMES[4:]  # 19 retinal biomarkers; camera geometry (cols 0-3) is never a model input
# heavy-tailed, strictly positive features -> log(x + eps) before standardising
LOG_EPS = {"laplacian_var": 1.0, "sobel_energy": 1.0, "dark_frac": 1e-3, "tophat_mean": 1e-3,
           "tophat_p99": 1e-3, "blackhat_mean": 1e-3, "blackhat_p99": 1e-3}
# label-free image-quality covariates used for the quality-adjusted anomaly score
QUALITY_COLS = ["laplacian_var", "sobel_energy", "dark_frac", "fov_coverage", "g_mean", "lab_l_mean",
                "clahe_std", "tophat_mean", "blackhat_mean", "red_green_ratio"]
DETECTORS = ["conv_masked_mse", "conv_peak_err", "hybrid_recon_err", "pca_recon_err", "iso_forest", "knn_dist"]


# =========================================================================== utils
def log(msg):
    print(f"[{(time.time() - T_START) / 60:6.1f} min] {msg}", flush=True)


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TimeBudget:
    """Lets long stages stop cleanly (state saved) so the run can be resumed by re-running the same command."""

    def __init__(self, minutes):
        self.limit = None if not minutes else time.time() + 60 * minutes

    def exceeded(self):
        return self.limit is not None and time.time() > self.limit


def robust_z(x, ref):
    """(x - median(ref)) / (1.4826 * MAD(ref)); falls back to std if MAD collapses."""
    med = np.median(ref)
    mad = 1.4826 * np.median(np.abs(ref - med))
    if mad < 1e-12:
        mad = ref.std() + 1e-12
    return (x - med) / mad


def robust_z_by_camera(x, cam, train_mask):
    """Per-camera robust z using TRAIN rows of that camera only (label-free)."""
    out = np.empty_like(x, dtype=np.float64)
    for c in np.unique(cam):
        m = cam == c
        ref = x[m & train_mask]
        out[m] = robust_z(x[m], ref if len(ref) >= 20 else x[train_mask])
    return out


def harmonize_features(X, cams, fit_mask, tau=30):
    """Per-camera mean/std matching to the global train distribution, with shrinkage tau
    (cameras with few train images are pulled toward the global statistics). Fit on `fit_mask` only."""
    X = X.astype(np.float64).copy()
    mu_g, sd_g = X[fit_mask].mean(0), X[fit_mask].std(0) + 1e-6
    for c in np.unique(cams):
        m = cams == c
        f = m & fit_mask
        n = int(f.sum())
        w = n / (n + tau)
        mu = w * X[f].mean(0) + (1 - w) * mu_g if n else mu_g
        sd = w * (X[f].std(0) + 1e-6) + (1 - w) * sd_g if n else sd_g
        X[m] = (X[m] - mu) / sd * sd_g + mu_g
    return X


def bootstrap_ci(metric_fn, *arrays, n_boot=500, seed=0, strat=None):
    """Percentile CI. If `strat` (binary array) is given, resample positives/negatives separately."""
    rng = np.random.default_rng(seed)
    vals = []
    if strat is not None:
        pos, neg = np.where(strat == 1)[0], np.where(strat == 0)[0]
    n = len(arrays[0])
    for _ in range(n_boot):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))] if strat is not None \
            else rng.integers(0, n, n)
        try:
            vals.append(metric_fn(*[a[idx] for a in arrays]))
        except ValueError:
            continue
    return tuple(np.percentile(vals, [2.5, 97.5])) if vals else (np.nan, np.nan)


# ============================================================ 1. dataset discovery
def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def discover_and_deduplicate(root_dir):
    """Scan Dataset A and Dataset B, verify duplicates by MD5, keep unique images."""
    sources = {
        "A": os.path.join(root_dir, "Dataset1", "A. RFMiD_All_Classes_Dataset", "1. Original Images"),
        "B": os.path.join(root_dir, "B. RFMiD_Challenge_Dataset", "B. RFMiD_Challenge_Dataset", "1. Original Images"),
    }
    split_map = {"a. Training Set": "train", "b. Validation Set": "val", "c. Testing Set": "test"}
    records_by_key, raw_counts, md5_same, md5_diff = {}, {"A": 0, "B": 0}, 0, 0

    for src, base in sources.items():
        if not os.path.isdir(base):
            raise FileNotFoundError(f"Missing image directory: {base}")
        for folder, split in split_map.items():
            for fname in sorted(os.listdir(os.path.join(base, folder))):
                if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                    continue
                raw_counts[src] += 1
                fpath = os.path.join(base, folder, fname)
                img_id = int(os.path.splitext(fname)[0])
                digest = _md5(fpath)
                rec = dict(split=split, image_id=img_id, filename=fname, path=fpath, md5=digest,
                           in_A=src == "A", in_B=src == "B")
                key = (split, img_id)
                if key not in records_by_key:
                    records_by_key[key] = rec
                elif records_by_key[key]["md5"] == digest:
                    md5_same += 1
                    records_by_key[key]["in_A"] |= src == "A"
                    records_by_key[key]["in_B"] |= src == "B"
                else:
                    md5_diff += 1
                    records_by_key[(split, f"{img_id}_{src}")] = rec

    order = {"train": 0, "val": 1, "test": 2}
    records = sorted(records_by_key.values(), key=lambda r: (order[r["split"]], r["image_id"]))
    summary = dict(raw_A=raw_counts["A"], raw_B=raw_counts["B"], unique_total=len(records),
                   md5_identical_pairs=md5_same, md5_distinct_pairs=md5_diff,
                   split_counts={s: sum(r["split"] == s for r in records) for s in order})
    return records, summary


# ============================================== 2. CV preprocessing & biomarkers
def crop_fundus_roi(bgr, out_size=224):
    """Detect non-black retinal FOV, crop tightly, aspect-preserving pad to square."""
    h, w = bgr.shape[:2]
    mask = (cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) > 10).astype(np.uint8)
    fov_coverage = float(mask.mean())
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bgr_c, mask_c = bgr, mask
    if contours:
        x, y, bw, bh = cv2.boundingRect(max(contours, key=cv2.contourArea))
        if bw > w * 0.25 and bh > h * 0.25:
            bgr_c, mask_c = bgr[y:y + bh, x:x + bw], mask[y:y + bh, x:x + bw]
    ch, cw = bgr_c.shape[:2]
    s = out_size / max(ch, cw)
    nh, nw = max(1, round(ch * s)), max(1, round(cw * s))
    res = cv2.resize(bgr_c, (nw, nh), interpolation=cv2.INTER_AREA)
    res_m = cv2.resize(mask_c, (nw, nh), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((out_size, out_size, 3), np.uint8)
    mcanvas = np.zeros((out_size, out_size), np.uint8)
    top, left = (out_size - nh) // 2, (out_size - nw) // 2
    canvas[top:top + nh, left:left + nw] = res
    mcanvas[top:top + nh, left:left + nw] = res_m
    return canvas, mcanvas, fov_coverage


def illumination_normalize(bgr, mask, sigma=28.0):
    """Remove smooth per-channel illumination inside the FOV, preserving local detail.

    Background is estimated with a large Gaussian blur. Each channel is re-centred to
    its original in-FOV median; values outside the FOV remain zero.
    """
    valid = mask > 0
    out = np.zeros_like(bgr)
    if valid.any():
        labels = cv2.distanceTransformWithLabels((~valid).astype(np.uint8), cv2.DIST_L2, 5,
                                                 labelType=cv2.DIST_LABEL_PIXEL)[1]
        coords = np.argwhere(valid)
        ys, xs = np.where(~valid)
        ids = np.clip(labels[ys, xs].astype(np.int64) - 1, 0, len(coords) - 1)
    for c in range(3):
        channel = bgr[..., c].astype(np.float32)
        # Reflect the nearest valid retinal pixels into the black exterior before
        # estimating the low-frequency field, preventing an edge dark halo.
        if valid.any():
            filled = channel.copy()
            filled[ys, xs] = channel[coords[ids, 0], coords[ids, 1]]
            smooth = cv2.GaussianBlur(filled, (0, 0), sigmaX=sigma, sigmaY=sigma,
                                      borderType=cv2.BORDER_REFLECT101)
            centered = channel - smooth + float(np.median(channel[valid]))
            lo, hi = np.percentile(centered[valid], [1, 99])
            centered = (centered - lo) * (255.0 / max(float(hi - lo), 1.0))
            out[..., c] = np.clip(centered, 0, 255).astype(np.uint8) * mask.astype(np.uint8)
    return out


def mask_aware_morphology(gray, mask, kernel):
    """Top/black-hat with nearest-valid reflection around the FOV edge.

    Responses are evaluated only where the original mask eroded by the kernel
    radius is valid, excluding boundary-generated structure.
    """
    radius = kernel.shape[0] // 2
    valid = mask > 0
    # Extend the image by reflection at the array edge, then fill non-FOV pixels
    # from the nearest FOV pixel so black corners cannot create artificial hats.
    dist, labels = cv2.distanceTransformWithLabels((~valid).astype(np.uint8), cv2.DIST_L2, 5,
                                                   labelType=cv2.DIST_LABEL_PIXEL)
    nearest = np.zeros_like(gray)
    nearest[valid] = gray[valid]
    if valid.any():
        # Label indices correspond to foreground pixels in row-major order.
        coords = np.argwhere(valid)
        ys, xs = np.where(~valid)
        ids = labels[ys, xs].astype(np.int64) - 1
        ids = np.clip(ids, 0, len(coords) - 1)
        nearest[ys, xs] = gray[coords[ids, 0], coords[ids, 1]]
    padded = cv2.copyMakeBorder(nearest, radius, radius, radius, radius, cv2.BORDER_REFLECT101)
    th = cv2.morphologyEx(padded, cv2.MORPH_TOPHAT, kernel)[radius:-radius, radius:-radius]
    bh = cv2.morphologyEx(padded, cv2.MORPH_BLACKHAT, kernel)[radius:-radius, radius:-radius]
    eval_mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))) > 0
    return th, bh, eval_mask


def extract_cv_biomarkers(orig_w, orig_h, roi_bgr, roi_mask, fov_coverage, preproc="v1",
                         sharp_bgr=None, sharp_mask=None):
    """Colour, quality, vessel-contrast and lesion-morphology features (23 values)."""
    inner = cv2.erode(roi_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
    if inner.sum() < 100:
        inner = roi_mask > 0
    if inner.sum() < 10:
        inner = np.ones(roi_mask.shape, bool)
    rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    r, g, b = rgb[..., 0][inner], rgb[..., 1][inner], rgb[..., 2][inner]
    r_m, g_m, b_m = float(r.mean()), float(g.mean()), float(b.mean())
    green = roi_bgr[:, :, 1]
    if preproc in ("v2", "e1"):
        # A 224-square ROI is scaled to a 512-pixel field diameter before
        # derivatives; interpolation is fixed across camera resolutions.
        sharp = sharp_bgr[:, :, 1] if sharp_bgr is not None else green
        smask = sharp_mask if sharp_mask is not None else roi_mask
        sin = cv2.erode(smask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))) > 0
        lap_var = float(cv2.Laplacian(sharp, cv2.CV_32F)[sin].var())
        sx, sy = cv2.Sobel(sharp, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(sharp, cv2.CV_32F, 0, 1, ksize=3)
        sobel = float(np.sqrt(sx ** 2 + sy ** 2)[sin].mean())
    else:
        lap_var = float(cv2.Laplacian(green, cv2.CV_32F)[inner].var())
        gx, gy = cv2.Sobel(green, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(green, cv2.CV_32F, 0, 1, ksize=3)
        sobel = float(np.sqrt(gx ** 2 + gy ** 2)[inner].mean())
    feature_bgr = roi_bgr
    if preproc in ("v2", "e2"):
        feature_bgr = illumination_normalize(roi_bgr, roi_mask)
        rgb = cv2.cvtColor(feature_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        r, g, b = rgb[..., 0][inner], rgb[..., 1][inner], rgb[..., 2][inner]
        r_m, g_m, b_m = float(r.mean()), float(g.mean()), float(b.mean())
        lab = cv2.cvtColor(feature_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        green = feature_bgr[:, :, 1]
    g_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(green)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    if preproc in ("v2", "e3"):
        th, bh, morph_mask = mask_aware_morphology(g_clahe, roi_mask, k)
        morph_inner = inner & morph_mask
    else:
        th = cv2.morphologyEx(g_clahe, cv2.MORPH_TOPHAT, k)
        bh = cv2.morphologyEx(g_clahe, cv2.MORPH_BLACKHAT, k)
        morph_inner = inner
    th, bh = th.astype(np.float32) / 255.0, bh.astype(np.float32) / 255.0
    thv, bhv = th[morph_inner], bh[morph_inner]
    feats = np.array([
        orig_w, orig_h, orig_w / max(orig_h, 1), fov_coverage, r_m, g_m, b_m, r.std(), g.std(), b.std(),
        lab[..., 0][inner].mean() / 255.0, lab[..., 1][inner].mean() / 255.0, lab[..., 2][inner].mean() / 255.0,
        r_m / max(g_m, 1e-4), (r_m + g_m) * 0.5 - b_m, lap_var, sobel, (green[inner] < 25).mean(),
        g_clahe[inner].std(), thv.mean(), np.percentile(thv, 99), bhv.mean(), np.percentile(bhv, 99),
    ], dtype=np.float32)
    return feats, g_clahe, th, bh


def _process_single(args):
    rec, preproc, resolution = args
    bgr = cv2.imread(rec["path"], cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Failed to read {rec['path']}")
    oh, ow = bgr.shape[:2]
    roi, mask, cov = crop_fundus_roi(bgr, 224)
    sharp_roi = sharp_mask = None
    if preproc in ("v2", "e1"):
        # Compute derivative features from the original image, scaled directly to
        # a 512-pixel FOV diameter; never upsample the 224-pixel model cache.
        sharp_roi, sharp_mask, _ = crop_fundus_roi(bgr, 512)
    feats, *_ = extract_cv_biomarkers(ow, oh, roi, mask, cov, preproc, sharp_roi, sharp_mask)
    if resolution == "high":
        model_source, model_mask, _ = crop_fundus_roi(bgr, 384)
    else:
        model_source, model_mask = roi, mask
    model_roi = illumination_normalize(model_source, model_mask, sigma=48.0 if resolution == "high" else 28.0) \
        if preproc in ("v2", "e2") else model_source
    embed_size, ae_size = (384, 256) if resolution == "high" else (224, 128)
    embed_roi = model_roi if resolution == "high" else cv2.resize(model_roi, (embed_size, embed_size), interpolation=cv2.INTER_AREA)
    ae_roi = cv2.resize(model_roi, (ae_size, ae_size), interpolation=cv2.INTER_AREA)
    return (cv2.cvtColor(embed_roi, cv2.COLOR_BGR2RGB), cv2.cvtColor(ae_roi, cv2.COLOR_BGR2RGB), feats, ow, oh)


def prepare_dataset_cache(records, cache_path, workers=8, preproc="v1", resolution="standard"):
    """Preprocess unique images in parallel; reuse the cache if it exists and matches the manifest."""
    if os.path.exists(cache_path):
        d = np.load(cache_path)
        ae_key, emb_key = (("rgb_256", "rgb_384") if resolution == "high" else ("rgb_128", "rgb_224"))
        rgb_ae, cvf = d[ae_key], d["cv_feats"]
        assert len(rgb_ae) == len(records), "cache/manifest mismatch: delete the cache to rebuild"
        for i, rec in enumerate(records):
            rec["orig_w"], rec["orig_h"] = int(cvf[i, 0]), int(cvf[i, 1])
        return rgb_ae, cvf, d
    n = len(records)
    embed_size, ae_size = (384, 256) if resolution == "high" else (224, 128)
    rgb_embed = np.empty((n, embed_size, embed_size, 3), np.uint8)
    rgb_ae = np.empty((n, ae_size, ae_size, 3), np.uint8)
    cvf = np.empty((n, len(CV_FEATURE_NAMES)), np.float32)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, (a, b, f, ow, oh) in enumerate(ex.map(_process_single, ((r, preproc, resolution) for r in records))):
            rgb_embed[i], rgb_ae[i], cvf[i] = a, b, f
            records[i]["orig_w"], records[i]["orig_h"] = ow, oh
            if (i + 1) % 500 == 0 or i + 1 == n:
                log(f"  preprocessed {i + 1}/{n}")
    embed_key, ae_key = (("rgb_384", "rgb_256") if resolution == "high" else ("rgb_224", "rgb_128"))
    np.savez_compressed(cache_path, **{embed_key: rgb_embed, ae_key: rgb_ae, "cv_feats": cvf})
    return rgb_ae, cvf, np.load(cache_path)


# ========================= 3. FOV masks and per-camera colour harmonisation
def compute_fov_masks(rgb):
    """Convex-hull FOV mask (eroded 2px so border/interpolation artefacts do not dominate any loss)."""
    out = np.zeros(rgb.shape[:3], np.uint8)
    k_close, k_erode = np.ones((5, 5), np.uint8), np.ones((5, 5), np.uint8)
    for i, im in enumerate(rgb):
        g = cv2.morphologyEx((im.max(axis=2) > 8).astype(np.uint8), cv2.MORPH_CLOSE, k_close)
        cnts, _ = cv2.findContours(g, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        m = np.zeros(g.shape, np.uint8)
        if cnts:
            cv2.fillConvexPoly(m, cv2.convexHull(max(cnts, key=cv2.contourArea)), 1)
        else:
            m[:] = 1
        out[i] = cv2.erode(m, k_erode)
    return out


def colour_gains(rgb, masks, cams, train_mask, tau=30):
    """Per-camera, per-channel gain = global train mean / camera train mean (inside FOV),
    shrunk toward 1 by n/(n+tau). Label-free; train statistics only."""
    def mean_rgb(sel):
        px = rgb[sel][masks[sel] > 0]
        return px.reshape(-1, 3).mean(0) if len(px) else np.ones(3)

    glob = mean_rgb(train_mask)
    gains = {}
    for c in np.unique(cams):
        f = (cams == c) & train_mask
        w = f.sum() / (f.sum() + tau)
        gains[c] = w * (glob / np.maximum(mean_rgb(f), 1e-3)) + (1 - w)
    return gains


def apply_gains(rgb, masks, cams, gains):
    out = rgb.copy()
    for c, g in gains.items():
        idx = np.where(cams == c)[0]
        for s in range(0, len(idx), 256):
            j = idx[s:s + 256]
            x = rgb[j].astype(np.float32) * g.astype(np.float32)[None, None, None, :]
            out[j] = (np.clip(x, 0, 255) * masks[j][..., None]).astype(np.uint8)
    return out


# ======================================================= 4. MobileNetV2 embeddings
@torch.no_grad()
def extract_mobilenet_embeddings(rgb_224, device, batch_size=64):
    from torchvision import models
    net = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT).to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    out = np.empty((len(rgb_224), 1280), np.float32)
    for s in range(0, len(rgb_224), batch_size):
        x = torch.from_numpy(rgb_224[s:s + batch_size]).permute(0, 3, 1, 2).float().to(device) / 255.0
        f = net.features((x - mean) / std).mean(dim=(2, 3))
        out[s:s + batch_size] = F.normalize(f, dim=1).cpu().numpy()
    return out


# ================================================ 5. FOV-masked Convolutional AE
class ConvRetinalAE(nn.Module):
    """Convolutional autoencoder: 128 or 256 px ROI -> 128-d latent -> reconstruction."""

    def __init__(self, latent_dim=128, input_size=128):
        super().__init__()
        def down(i, o): return [nn.Conv2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.SiLU()]
        def up(i, o): return [nn.ConvTranspose2d(i, o, 4, 2, 1), nn.BatchNorm2d(o), nn.SiLU()]
        channels = [32, 64, 128, 256] + ([256] if input_size == 256 else [])
        enc, cin = [], 3
        for cout in channels:
            enc.extend(down(cin, cout)); cin = cout
        self.enc = nn.Sequential(*enc)
        self.fc_enc = nn.Linear(256 * 8 * 8, latent_dim)
        self.fc_dec = nn.Linear(latent_dim, 256 * 8 * 8)
        dec, cin = [], channels[-1]
        for cout in reversed(channels[:-1]):
            dec.extend(up(cin, cout)); cin = cout
        dec.extend([nn.ConvTranspose2d(cin, 3, 4, 2, 1), nn.Sigmoid()])
        self.dec = nn.Sequential(*dec)

    def encode(self, x):
        return self.fc_enc(self.enc(x).flatten(1))

    def forward(self, x):
        z = self.encode(x)
        return self.dec(self.fc_dec(z).view(-1, 256, 8, 8)), z


def ssim_map(a, b, win=7):
    c1, c2, p = 0.01 ** 2, 0.03 ** 2, win // 2
    mu_a, mu_b = F.avg_pool2d(a, win, 1, p), F.avg_pool2d(b, win, 1, p)
    va = F.avg_pool2d(a * a, win, 1, p) - mu_a ** 2
    vb = F.avg_pool2d(b * b, win, 1, p) - mu_b ** 2
    cab = F.avg_pool2d(a * b, win, 1, p) - mu_a * mu_b
    return (((2 * mu_a * mu_b + c1) * (2 * cab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))).mean(1, keepdim=True)


def masked_recon_loss(pred, tgt, m):
    """Per-image FOV-masked MSE + 0.1 L1 + 0.1 (1-SSIM): black padding / margins never count."""
    area = m.sum((1, 2, 3)).clamp_min(1.0)
    mse = (((pred - tgt) ** 2) * m).sum((1, 2, 3)) / (area * 3)
    l1 = ((pred - tgt).abs() * m).sum((1, 2, 3)) / (area * 3)
    ss = ((1 - ssim_map(pred, tgt)) * m).sum((1, 2, 3)) / area
    return (mse + 0.1 * l1 + 0.1 * ss).mean()


def _batch(x_u8, m_u8, idx, device):
    x = torch.from_numpy(x_u8[idx]).permute(0, 3, 1, 2).float().div(255.0).to(device)
    m = torch.from_numpy(m_u8[idx]).unsqueeze(1).float().to(device)
    return x, m


def train_conv_ae(rgb128, masks, splits, device, out_dir, epochs, batch_size, lr, patience, budget, input_size=128):
    """Train on the train split, early-stop on val. Resumable: state is saved every epoch."""
    tr_idx, va_idx = np.where(splits == "train")[0], np.where(splits == "val")[0]
    model = ConvRetinalAE(input_size=input_size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    state_p, best_p = os.path.join(out_dir, "conv_ae_state.pt"), os.path.join(out_dir, "conv_ae_best.pt")
    ep0, best, bad, hist = 0, float("inf"), 0, {"train_loss": [], "val_loss": []}
    if os.path.exists(state_p):
        st = torch.load(state_p, map_location=device, weights_only=False)
        if st.get("epochs") == epochs:
            model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
            ep0, best, bad, hist = st["epoch"], st["best"], st["bad"], st["hist"]
            log(f"  [ConvAE] resumed at epoch {ep0}/{epochs}")
    g = torch.Generator().manual_seed(SEED)
    for ep in range(ep0 + 1, epochs + 1):
        if bad >= patience:
            break
        model.train()
        perm = tr_idx[torch.randperm(len(tr_idx), generator=g).numpy()]
        tr_sum = 0.0
        for s in range(0, len(perm), batch_size):
            idx = np.sort(perm[s:s + batch_size])
            if len(idx) < 2:
                continue
            x, m = _batch(rgb128, masks, idx, device)
            fl = torch.rand(len(idx), device=device) < 0.5          # random horizontal / vertical flips
            x, m = torch.where(fl.view(-1, 1, 1, 1), x.flip(3), x), torch.where(fl.view(-1, 1, 1, 1), m.flip(3), m)
            fl = torch.rand(len(idx), device=device) < 0.5
            x, m = torch.where(fl.view(-1, 1, 1, 1), x.flip(2), x), torch.where(fl.view(-1, 1, 1, 1), m.flip(2), m)
            opt.zero_grad()
            loss = masked_recon_loss(model(x)[0], x, m)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tr_sum += loss.item() * len(idx)
        sched.step()
        model.eval()
        va_sum = 0.0
        with torch.no_grad():
            for s in range(0, len(va_idx), batch_size):
                x, m = _batch(rgb128, masks, va_idx[s:s + batch_size], device)
                va_sum += masked_recon_loss(model(x)[0], x, m).item() * len(x)
        tr_l, va_l = tr_sum / len(tr_idx), va_sum / len(va_idx)
        hist["train_loss"].append(tr_l); hist["val_loss"].append(va_l)
        if va_l < best - 1e-6:
            best, bad = va_l, 0
            torch.save(model.state_dict(), best_p)
        else:
            bad += 1
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=ep,
                        best=best, bad=bad, hist=hist, epochs=epochs), state_p)
        log(f"  [ConvAE] epoch {ep:02d}/{epochs}  train={tr_l:.5f}  val={va_l:.5f}  best={best:.5f}")
        if budget.exceeded() and ep < epochs and bad < patience:
            log("  time budget reached -> state saved. Re-run the same command to resume.")
            sys.exit(3)

    model.load_state_dict(torch.load(best_p, map_location=device))
    model.eval()
    n = len(rgb128)
    mse, peak, lat = np.empty(n, np.float32), np.empty(n, np.float32), np.empty((n, 128), np.float32)
    with torch.no_grad():
        for s in range(0, n, batch_size):
            idx = np.arange(s, min(s + batch_size, n))
            x, m = _batch(rgb128, masks, idx, device)
            rec, z = model(x)
            err = ((rec - x) ** 2).mean(1)                                   # B,H,W per-pixel error
            mm = m[:, 0]
            area = mm.sum((1, 2))
            mse[idx] = ((err * mm).sum((1, 2)) / area.clamp_min(1)).cpu().numpy()
            for j in range(len(idx)):                                        # top-2% pixel error inside the FOV
                e = err[j][mm[j] > 0]
                k = max(1, int(0.02 * e.numel()))
                peak[idx[j]] = e.topk(k).values.mean().item()
            lat[idx] = z.cpu().numpy()
    return hist, mse, peak, lat


# ================================================== 6. Hybrid multimodal AE
class HybridFeatureAE(nn.Module):
    def __init__(self, in_dim, latent_dim):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(in_dim, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Dropout(0.15),
                                     nn.Linear(256, 128), nn.BatchNorm1d(128), nn.SiLU(), nn.Linear(128, latent_dim))
        self.decoder = nn.Sequential(nn.Linear(latent_dim, 128), nn.BatchNorm1d(128), nn.SiLU(),
                                     nn.Linear(128, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Linear(256, in_dim))

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z


def build_fused_input(cv_feats, embs, conv_lat, cams, splits, harmonize, tau):
    """Log-transform heavy-tailed biomarkers, (optionally) per-camera harmonise every block with train
    statistics, standardise on train, clip to +-5 sd, weight each block by 1/sqrt(d) so the 19 biomarkers
    are not drowned by 1280 CNN dims."""
    tr = splits == "train"
    bio = cv_feats[:, 4:].astype(np.float64).copy()
    for j, name in enumerate(BIOMARKERS):
        if name in LOG_EPS:
            bio[:, j] = np.log(np.maximum(bio[:, j], 0) + LOG_EPS[name])
    blocks = []
    for X in (bio, embs.astype(np.float64), conv_lat.astype(np.float64)):
        if harmonize:
            X = harmonize_features(X, cams, tr, tau)
        Xs = np.clip(StandardScaler().fit(X[tr]).transform(X), -5, 5) / np.sqrt(X.shape[1])
        blocks.append(Xs)
    return np.hstack(blocks).astype(np.float32)


def train_hybrid_ae(x, splits, dim, seed, device, epochs, batch_size=64):
    """Denoising fusion AE. Early-stopped on val MSE. Returns model, history, val R^2."""
    torch.manual_seed(seed); np.random.seed(seed)
    tr, va = splits == "train", splits == "val"
    xt = torch.from_numpy(x)
    x_std = torch.from_numpy(x[tr].std(0) + 1e-8).to(device)
    xtr, xva = xt[tr].to(device), xt[va].to(device)
    model = HybridFeatureAE(x.shape[1], dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, best_state, hist, bad = float("inf"), None, {"train_loss": [], "val_loss": []}, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr), device=device)
        tot = 0.0
        for s in range(0, len(perm), batch_size):
            b = xtr[perm[s:s + batch_size]]
            if len(b) < 2:
                continue
            opt.zero_grad()
            loss = F.mse_loss(model(b + 0.1 * x_std * torch.randn_like(b))[0], b)   # denoising objective
            loss.backward(); opt.step()
            tot += loss.item() * len(b)
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = F.mse_loss(model(xva)[0], xva).item()
        hist["train_loss"].append(tot / len(xtr)); hist["val_loss"].append(vl)
        if vl < best - 1e-9:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 15:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        rec = model(xva)[0].cpu().numpy()
    mu = x[tr].mean(0)
    r2 = 1 - ((x[va] - rec) ** 2).sum() / ((x[va] - mu) ** 2).sum()
    return model, hist, float(r2)


@torch.no_grad()
def hybrid_outputs(model, x, device):
    model.eval()
    xt = torch.from_numpy(x).to(device)
    rec, z = model(xt)
    return ((rec - xt) ** 2).mean(1).cpu().numpy(), z.cpu().numpy()


# ======================================================= 7. Unsupervised ML suite
def nmi(a, b):
    return float(normalized_mutual_info_score(a, b))


def select_k(z_tr, z_va, ks, seed, n_boot=15, min_frac=0.02):
    """Composite LABEL-FREE choice of k: mean rank of val silhouette (up), val Davies-Bouldin (down),
    bootstrap-stability ARI (up) and held-out GMM log-likelihood (up). Clusters smaller than
    `min_frac` of train are ineligible."""
    rows = []
    rng = np.random.default_rng(seed)
    for k in ks:
        km = KMeans(k, n_init=20, random_state=seed).fit(z_tr)
        lab_va = km.predict(z_va)
        aris = [adjusted_rand_score(km.labels_, KMeans(k, n_init=3, random_state=seed + b)
                                    .fit(z_tr[rng.integers(0, len(z_tr), len(z_tr))]).predict(z_tr))
                for b in range(n_boot)]
        gmm = GaussianMixture(k, covariance_type="diag", n_init=2, random_state=seed).fit(z_tr)
        rows.append(dict(k=k, train_sil=float(silhouette_score(z_tr, km.labels_)),
                         val_sil=float(silhouette_score(z_va, lab_va)), val_db=float(davies_bouldin_score(z_va, lab_va)),
                         boot_ari=float(np.mean(aris)), boot_ari_sd=float(np.std(aris)),
                         val_gmm_ll=float(gmm.score(z_va)), val_gmm_bic=float(gmm.bic(z_va)),
                         min_cluster_frac=float(np.bincount(km.labels_, minlength=k).min() / len(z_tr))))
    d = pd.DataFrame(rows)
    d["mean_rank"] = (d.val_sil.rank(ascending=False) + d.val_db.rank(ascending=True) +
                      d.boot_ari.rank(ascending=False) + d.val_gmm_ll.rank(ascending=False)) / 4
    d["eligible"] = d.min_cluster_frac >= min_frac
    pool = d[d.eligible] if d.eligible.any() else d
    best_k = int(pool.sort_values(["mean_rank", "k"]).iloc[0].k)
    return d, best_k


def cluster_stability(z, tr_mask, k, seeds=(42, 43, 44, 45, 46)):
    """Mean pairwise ARI of K-Means over different init seeds (same latent)."""
    labs = [KMeans(k, n_init=5, random_state=s).fit(z[tr_mask]).predict(z) for s in seeds]
    aris = [adjusted_rand_score(labs[i], labs[j]) for i in range(len(labs)) for j in range(i + 1, len(labs))]
    return float(np.mean(aris))


def run_unsupervised_ml(z, splits, cams, k_range, seed, do_tsne=True):
    tr, va, te = splits == "train", splits == "val", splits == "test"
    # centre on train and divide by ONE global scale: relative axis variances are preserved, so low-variance
    # (noise) axes are not inflated to the weight of the informative ones (per-axis StandardScaler did exactly that)
    zn = (z - z[tr].mean(0)) / np.sqrt(z[tr].var(0).sum() / z.shape[1])
    pca = PCA(n_components=min(20, zn.shape[1]), random_state=seed).fit(zn[tr])
    z_pca = pca.transform(zn)

    sweep, k = select_k(zn[tr], zn[va], k_range, seed)
    km = KMeans(k, n_init=50, random_state=seed).fit(zn[tr])
    cl = km.predict(zn)
    gmm = GaussianMixture(k, covariance_type="diag", n_init=3, random_state=seed).fit(zn[tr])
    split_metrics = {}
    for name, m in (("train", tr), ("val", va), ("test", te)):
        split_metrics[name] = dict(silhouette=float(silhouette_score(zn[m], cl[m])),
                                   calinski_harabasz=float(calinski_harabasz_score(zn[m], cl[m])),
                                   davies_bouldin=float(davies_bouldin_score(zn[m], cl[m])),
                                   cluster_counts={int(c): int((cl[m] == c).sum()) for c in range(k)})
    sil_ci = bootstrap_ci(lambda a, b: silhouette_score(a, b), zn[te], cl[te], n_boot=200)
    split_metrics["test"]["silhouette_ci95"] = [float(sil_ci[0]), float(sil_ci[1])]

    # anomaly detectors that live in latent space (fit on train only)
    iso = IsolationForest(n_estimators=300, random_state=seed).fit(zn[tr])
    nn_ = NearestNeighbors(n_neighbors=11).fit(zn[tr])
    d, _ = nn_.kneighbors(zn)
    knn = np.where(tr, d[:, 1:].mean(1), d[:, :10].mean(1))                  # train rows: drop self (distance 0)
    tsne = TSNE(2, perplexity=30, init="pca", learning_rate="auto", random_state=seed).fit_transform(z_pca[:, :16]) \
        if do_tsne else np.zeros((len(z), 2))
    return dict(best_k=k, sweep=sweep, split_metrics=split_metrics, z_norm=zn, z_pca=z_pca, tsne=tsne, cluster_ids=cl,
                centroid_dist=np.linalg.norm(zn - km.cluster_centers_[cl], axis=1), gmm_prob=gmm.predict_proba(zn).max(1),
                gmm_cluster=gmm.predict(zn), iso=-iso.decision_function(zn), knn=knn, pca_var=pca.explained_variance_ratio_)


# ============================================ 8. Anomaly score construction
def quality_design(df, train_mask):
    """Label-free covariates for quality adjustment: log-sharpness/contrast/exposure features + camera dummies."""
    Q = pd.DataFrame({c: (np.log(df[c].clip(lower=0) + LOG_EPS.get(c, 1e-3)) if c in LOG_EPS else df[c])
                      for c in QUALITY_COLS})
    Q = np.c_[Q.values, pd.get_dummies(df["camera"]).astype(float).values]
    return StandardScaler().fit(Q[train_mask]).transform(Q)


def residualize(score, Q, train_mask, alpha=10.0):
    """Remove the part of `score` explained by quality/camera covariates (ridge fit on TRAIN rows only)."""
    return score - Ridge(alpha=alpha).fit(Q[train_mask], score[train_mask]).predict(Q)


def build_anomaly_scores(df, raw, train_mask):
    cam = df["camera"].values
    out = {}
    for name in DETECTORS:
        x = np.asarray(raw[name], np.float64)
        x = np.log(np.maximum(x, 1e-12)) if name in ("conv_masked_mse", "conv_peak_err", "hybrid_recon_err",
                                                     "pca_recon_err", "knn_dist") else x
        out[f"rz_{name}"] = robust_z_by_camera(x, cam, train_mask)
        out[f"gz_{name}"] = robust_z(x, x[train_mask])                            # camera-agnostic variant
    comb = np.mean([out[f"rz_{n}"] for n in DETECTORS], 0)
    out["combined_anomaly_rz"] = comb                                             # primary, declared a priori
    out["combined_anomaly_global"] = np.mean([out[f"gz_{n}"] for n in DETECTORS], 0)
    Q = quality_design(df, train_mask)
    adj = residualize(comb, Q, train_mask)
    out["combined_anomaly_qadj"] = robust_z(adj, adj[train_mask])                 # camera- AND quality-adjusted
    return out


def quality_dependence(cl, log_sharp, cams, z, Q, tr, va):
    """LABEL-FREE: how much does a clustering just sort images by quality / camera?
    eta2_sharpness = share of log-sharpness variance explained by cluster membership;
    nmi_sharpness_quartile = NMI(cluster, global sharpness quartile);
    latent_var_explained_by_quality = val R^2 of the latent axes predicted from quality+camera covariates."""
    q4 = pd.qcut(pd.Series(log_sharp).rank(method="first"), 4, labels=False).values
    g = pd.Series(log_sharp).groupby(cl)
    eta2 = float(((g.mean() - log_sharp.mean()) ** 2 * g.size()).sum() / ((log_sharp - log_sharp.mean()) ** 2).sum())
    pred = Ridge(alpha=10.0).fit(Q[tr], z[tr]).predict(Q[va])
    r2 = 1 - ((z[va] - pred) ** 2).sum() / ((z[va] - z[tr].mean(0)) ** 2).sum()
    return dict(eta2_sharpness=eta2, nmi_sharpness_quartile=nmi(cl, q4), nmi_camera=nmi(cl, cams),
                latent_var_explained_by_quality=float(r2))


# =========================================================== 9. Visualisation
def save_eda_figure(df, path):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5), dpi=130)
    df.groupby(["split", "camera"]).size().unstack(fill_value=0).reindex(["train", "val", "test"]) \
        .plot(kind="bar", stacked=True, ax=ax[0], colormap="viridis")
    ax[0].set_title("Images by split and camera"); ax[0].tick_params(axis="x", rotation=0)
    for c, g in df.groupby("camera"):
        ax[1].hist(np.log1p(g["laplacian_var"]), bins=30, alpha=0.55, label=c, density=True)
    ax[1].set_title("Sharpness by camera (log1p Laplacian var)"); ax[1].legend(fontsize=8)
    sc = ax[2].scatter(df["red_green_ratio"], df["tophat_p99"], c=df["blackhat_p99"], cmap="magma", s=8, alpha=0.6)
    plt.colorbar(sc, ax=ax[2], label="Black-hat p99")
    ax[2].set_xlabel("Red/green ratio"); ax[2].set_ylabel("Top-hat p99")
    ax[2].set_title(f"Biomarkers across {len(df):,} retinas")
    plt.tight_layout(); plt.savefig(path); plt.close(fig)


def save_cv_examples_figure(records, path):
    idxs = [i for i in (0, 250, 900, 1800) if i < len(records) and os.path.exists(records[i]["path"])]
    if not idxs:
        log("  (original images not found - skipping CV example figure)")
        return
    fig, ax = plt.subplots(len(idxs), 4, figsize=(13, 3.2 * len(idxs)), dpi=120)
    ax = np.atleast_2d(ax)
    for r, i in enumerate(idxs):
        bgr = cv2.imread(records[i]["path"]); oh, ow = bgr.shape[:2]
        roi, mask, cov = crop_fundus_roi(bgr, 224)
        _, gc, th, bh = extract_cv_biomarkers(ow, oh, roi, mask, cov)
        ims = [cv2.cvtColor(cv2.resize(bgr, (224, 150)), cv2.COLOR_BGR2RGB), cv2.cvtColor(roi, cv2.COLOR_BGR2RGB), gc,
               np.stack([np.clip(th * 4, 0, 1), np.clip(bh * 4, 0, 1), np.zeros_like(th)], -1)]
        for c, im in enumerate(ims):
            ax[r, c].imshow(im, cmap="gray" if c == 2 else None); ax[r, c].axis("off")
            if r == 0:
                ax[r, c].set_title(["Original", "FOV ROI crop", "Green CLAHE", "Morphology (R=bright, G=dark)"][c], fontsize=10)
    plt.tight_layout(); plt.savefig(path); plt.close(fig)


def save_training_curves(conv_hist, hyb_hist, path):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4), dpi=130)
    for a, h, t in ((ax[0], conv_hist, "ConvRetinalAE (FOV-masked MSE+L1+SSIM)"), (ax[1], hyb_hist, "HybridFeatureAE (denoising MSE)")):
        a.plot(h["train_loss"], label="train"); a.plot(h["val_loss"], label="val")
        a.set_title(t); a.set_xlabel("epoch"); a.legend(); a.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(path); plt.close(fig)


def save_k_and_camera_figure(res, cams, ncam_none, path):
    sw = res["sweep"]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6), dpi=130)
    ax[0].plot(sw.k, sw.val_sil, "o-", label="val silhouette"); ax[0].plot(sw.k, sw.boot_ari, "s-", label="bootstrap ARI")
    ax[0].plot(sw.k, sw.mean_rank / sw.mean_rank.max(), "k--", alpha=0.5, label="composite rank (norm.)")
    ax[0].axvline(res["best_k"], color="r", ls="--"); ax[0].set_title(f"Label-free k selection (k={res['best_k']})")
    ax[0].set_xlabel("k"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
    comp = pd.crosstab(res["cluster_ids"], cams, normalize="index")
    comp.plot(kind="bar", stacked=True, ax=ax[1], colormap="viridis")
    ax[1].set_title("Camera composition per cluster (harmonised)"); ax[1].set_xlabel("cluster"); ax[1].tick_params(axis="x", rotation=0)
    ax[2].bar(["no harmonisation", "per-camera harmonised"], [ncam_none, nmi(res["cluster_ids"], cams)], color=["#c0392b", "#27ae60"])
    ax[2].set_ylabel("NMI(cluster, camera)  (lower = less camera confound)"); ax[2].set_title("Camera confound")
    plt.tight_layout(); plt.savefig(path); plt.close(fig)


def save_latent_figure(res, df, path):
    t = res["tsne"]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8), dpi=130)
    for a, c, cm, ttl in ((ax[0], res["cluster_ids"], "tab10", "K-Means cluster"),
                          (ax[1], pd.factorize(df["camera"])[0], "Set1", "Camera"),
                          (ax[2], df["combined_anomaly_rz"].clip(-3, 6), "coolwarm", "Combined anomaly z")):
        s = a.scatter(t[:, 0], t[:, 1], c=c, cmap=cm, s=7, alpha=0.7); a.set_title(ttl); plt.colorbar(s, ax=a)
    plt.tight_layout(); plt.savefig(path); plt.close(fig)


def save_exemplars_figure(rgb128, df, path, n_cols=5):
    k = df["cluster_id"].nunique()
    fig, ax = plt.subplots(k + 1, n_cols, figsize=(12, 2.3 * (k + 1)), dpi=120)
    for c in range(k):
        for j, idx in enumerate(df[df.cluster_id == c].sort_values("centroid_dist").head(n_cols).index):
            ax[c, j].imshow(rgb128[idx]); ax[c, j].axis("off"); ax[c, j].set_title(f"{df.split[idx]} #{df.image_id[idx]}", fontsize=8)
        ax[c, 0].text(-0.1, 0.5, f"C{c} (n={int((df.cluster_id == c).sum())})", transform=ax[c, 0].transAxes, ha="right", fontsize=9)
    for j, idx in enumerate(df.sort_values("combined_anomaly_qadj", ascending=False).head(n_cols).index):
        ax[k, j].imshow(rgb128[idx]); ax[k, j].axis("off")
        ax[k, j].set_title(f"{df.split[idx]} #{df.image_id[idx]} z={df.combined_anomaly_qadj[idx]:.1f}", fontsize=8)
    ax[k, 0].text(-0.1, 0.5, "Top anomalies\n(quality-adj.)", transform=ax[k, 0].transAxes, ha="right", fontsize=9, color="darkred")
    plt.tight_layout(); plt.savefig(path, bbox_inches="tight"); plt.close(fig)


# ======================================= 10. Post-hoc label audit (labels read ONCE)
def load_labels(labels_dir):
    parts = []
    for split, fn in (("train", "train_labels.csv"), ("val", "val_labels.csv"), ("test", "test_labels.csv")):
        p = os.path.join(labels_dir, fn)
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        d = pd.read_csv(p, encoding="utf-8-sig"); d.columns = [c.strip() for c in d.columns]
        d["split"] = split; parts.append(d)
    return pd.concat(parts, ignore_index=True)


def cramers_v(a, b):
    ct = pd.crosstab(a, b).values
    chi2 = stats.chi2_contingency(ct, correction=False)[0]
    return float(np.sqrt(chi2 / (ct.sum() * (min(ct.shape) - 1))))


def posthoc_label_audit(df, labels_dir, out_dir, min_pos_train=15, min_pos_test=10):
    """Attach labels AFTER everything is frozen. Nothing here feeds back into any model."""
    lab = load_labels(labels_dir)
    m = df.merge(lab.rename(columns={"ID": "image_id"}), on=["split", "image_id"], how="left")
    assert len(m) == len(df)
    miss = int(m["Disease_Risk"].isna().sum())
    dis_cols = [c for c in lab.columns if c not in ("ID", "split", "Disease_Risk")]
    y = m["Disease_Risk"].fillna(-1).astype(int).values
    tr, va, te = [(m.split == s).values & (y >= 0) for s in ("train", "val", "test")]
    cam = m["camera"].values
    Q = quality_design(m, (m.split == "train").values)
    rep = dict(images_without_label=miss, label_rows_unmatched=int(len(lab) - (len(m) - miss)))

    scores = {c: m[c].values for c in ["combined_anomaly_rz", "combined_anomaly_global", "combined_anomaly_qadj"] +
              [f"rz_{n}" for n in DETECTORS]}
    scores["sharpness_only (-laplacian_var)"] = -m["laplacian_var"].values  # reference: a trivial cue

    # (a) headline AUROC, all splits, CI on test; (b) quality-residualised AUROC (test)
    rows = []
    for name, s in scores.items():
        for sp, mk in (("train", tr), ("val", va), ("test", te)):
            a = roc_auc_score(y[mk], s[mk])
            lo, hi = bootstrap_ci(roc_auc_score, y[mk], s[mk], n_boot=1000, strat=y[mk]) if sp == "test" else (np.nan, np.nan)
            res = residualize(s, Q, (m.split == "train").values)
            rows.append(dict(score=name, split=sp, auroc=a, lo=lo, hi=hi, auroc_quality_resid=roc_auc_score(y[mk], res[mk]),
                             mw_p=float(stats.mannwhitneyu(s[mk][y[mk] == 1], s[mk][y[mk] == 0]).pvalue)))
    head = pd.DataFrame(rows); head.to_csv(os.path.join(out_dir, "posthoc_headline_auroc.csv"), index=False)

    # (c) within-camera AUROC (all splits pooled -> enough rows for the small camera)
    wc = []
    ok = y >= 0
    for c in np.unique(cam):
        mk = ok & (cam == c)
        for name in ("combined_anomaly_rz", "combined_anomaly_qadj", "sharpness_only (-laplacian_var)"):
            if y[mk].sum() > 3 and (1 - y[mk]).sum() > 3:
                lo, hi = bootstrap_ci(roc_auc_score, y[mk], scores[name][mk], n_boot=500, strat=y[mk])
                wc.append(dict(camera=c, n=int(mk.sum()), prevalence=float(y[mk].mean()), score=name,
                               auroc=roc_auc_score(y[mk], scores[name][mk]), lo=lo, hi=hi))
    pd.DataFrame(wc).to_csv(os.path.join(out_dir, "posthoc_within_camera_auroc.csv"), index=False)
    w = pd.DataFrame(wc)
    strat = {}
    for name in ("combined_anomaly_rz", "combined_anomaly_qadj"):
        s = w[w.score == name]
        strat[name] = float(np.average(s.auroc, weights=s.n)) if len(s) else None

    # (d) clusters vs labels (+ vs camera), permutation test on NMI -- for the primary clustering and the
    # quality-adjusted variant (suffix _qresid). Both are reported (rule 5.2).
    rep["cluster"] = {}
    for col, suf in (("cluster_id", ""), ("cluster_id_qresid", "_qresid")):
        if col not in m:
            continue
        cl = m[col].values
        rng = np.random.default_rng(0)
        obs = nmi(cl[ok], y[ok])
        perm_p = (1 + sum(nmi(cl[ok], rng.permutation(y[ok])) >= obs for _ in range(999))) / 1000
        rep["cluster"][col] = dict(nmi_disease_risk=obs, nmi_perm_p=perm_p, cramers_v_disease_risk=cramers_v(cl[ok], y[ok]),
                                   ari_disease_risk=float(adjusted_rand_score(y[ok], cl[ok])),
                                   nmi_camera_all=nmi(cl, cam), nmi_camera_test=nmi(cl[te], cam[te]))
        enr = []
        for d in ["Disease_Risk"] + dis_cols:
            v = m[d].fillna(-1).astype(int).values; mk = v >= 0
            ct = pd.crosstab(cl[mk], v[mk])
            if ct.shape[1] < 2 or v[mk].sum() == 0:
                continue
            prev = pd.Series(v[mk]).groupby(cl[mk]).mean()
            enr.append(dict(label=d, n_pos=int(v[mk].sum()), overall=float(v[mk].mean()),
                            chi2_p=float(stats.chi2_contingency(ct, correction=False)[1]), cramers_v=cramers_v(cl[mk], v[mk]),
                            max_lift=float(prev.max() / v[mk].mean()), argmax_cluster=int(prev.idxmax()),
                            **{f"prev_c{c}": float(p) for c, p in prev.items()}))
        enr = pd.DataFrame(enr).sort_values("chi2_p")
        enr["q_bh"] = stats.false_discovery_control(enr.chi2_p.values, method="bh")
        enr.to_csv(os.path.join(out_dir, f"posthoc_cluster_enrichment{suf}.csv"), index=False)
    cl = m["cluster_id"].values

    # (e) per-disease one-vs-normal AUROC with bootstrap CI. Reported only if the disease has >= min_pos_train
    # train positives (doc rule) AND >= min_pos_test test positives (a 4-image AUROC is not a result).
    pdz, normal = [], (y == 0)
    for d in dis_cols:
        v = m[d].fillna(0).astype(int).values
        npos_tr, npos_te = int(v[(m.split == "train").values].sum()), int(v[te].sum())
        row = dict(disease=d, n_pos_train=npos_tr, n_pos_test=npos_te,
                   evaluated=(npos_tr >= min_pos_train) and (npos_te >= min_pos_test))
        mk = te & ((v == 1) | normal)
        if row["evaluated"]:
            for name in ("combined_anomaly_rz", "combined_anomaly_qadj", "sharpness_only (-laplacian_var)"):
                lo, hi = bootstrap_ci(roc_auc_score, v[mk], scores[name][mk], n_boot=300, strat=v[mk])
                row[f"auroc_{name}"] = roc_auc_score(v[mk], scores[name][mk])
                row[f"lo_{name}"], row[f"hi_{name}"] = lo, hi
        pdz.append(row)
    pdz = pd.DataFrame(pdz); pdz.to_csv(os.path.join(out_dir, "posthoc_per_disease_auroc.csv"), index=False)

    # (f) precision@k of the primary score on test
    order = np.argsort(-scores["combined_anomaly_rz"][te]); yt = y[te][order]
    rep["precision_at_k_test"] = {int(k): float(yt[:k].mean()) for k in (20, 40, 60, 100, 150)}
    rep["test_base_rate"] = float(y[te].mean())
    t = head[head.split == "test"].set_index("score")
    rep["headline_test"] = {n: dict(auroc=float(t.loc[n, "auroc"]), ci95=[float(t.loc[n, "lo"]), float(t.loc[n, "hi"])],
                                    auroc_quality_resid=float(t.loc[n, "auroc_quality_resid"]), mw_p=float(t.loc[n, "mw_p"]))
                            for n in t.index}
    rep["camera_stratified_auroc_all_splits"] = strat
    rep["per_disease_n_evaluated"] = int(pdz.evaluated.sum())
    rep["per_disease_macro_auroc"] = {n: float(pdz[f"auroc_{n}"].mean()) for n in
                                      ("combined_anomaly_rz", "combined_anomaly_qadj", "sharpness_only (-laplacian_var)")
                                      if f"auroc_{n}" in pdz}

    # ROC figure
    fig, ax = plt.subplots(figsize=(5.5, 5), dpi=130)
    for n in ("combined_anomaly_rz", "combined_anomaly_qadj", "rz_conv_masked_mse", "sharpness_only (-laplacian_var)"):
        f, t_, _ = roc_curve(y[te], scores[n][te]); ax.plot(f, t_, label=f"{n} ({roc_auc_score(y[te], scores[n][te]):.3f})")
    ax.plot([0, 1], [0, 1], "k:"); ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.legend(fontsize=7); ax.set_title("Test ROC vs Disease_Risk (post hoc)")
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, "fig_posthoc_roc.png")); plt.close(fig)

    # merged CSV for supervised_track.py / finetune_cnn.py (expects lbl_* columns)
    ren = {c: f"lbl_{c}" for c in ["Disease_Risk"] + dis_cols}
    m.rename(columns=ren).drop(columns=["ID"], errors="ignore").to_csv(
        os.path.join(out_dir, "rfmid_predictions_with_labels.csv"), index=False)
    with open(os.path.join(out_dir, "posthoc_label_audit.json"), "w") as f:
        json.dump(rep, f, indent=2, default=float)
    return rep


# ===================================================================== main
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=r"e:\PENDRIVE", help="dataset root (only needed to build manifest/cache)")
    ap.add_argument("--cache_dir", default=None, help="folder with records_manifest.json, rfmid_preprocessed_cache.npz, "
                                                      "mobilenetv2_embs.npy (default: <root>/rfmid_outputs)")
    ap.add_argument("--preproc", choices=["v1", "v2", "e1", "e2", "e3"], default="v1",
                    help="v1 preserves the original preprocessing; v2 combines fixed-scale sharpness, illumination normalization and mask-aware morphology; e1/e2/e3 isolate each change")
    ap.add_argument("--resolution", choices=["standard", "high"], default="standard",
                    help="standard uses 128 px AE / 224 px MobileNet; high uses 256 px AE / 384 px MobileNet from original images")
    ap.add_argument("--overwrite", action="store_true", help="allow replacement of an existing report/checkpoint in --out_dir")
    ap.add_argument("--out_dir", default=None, help="results folder (default: <cache_dir>/opt)")
    ap.add_argument("--labels_dir", default=None, help="OPTIONAL folder with train/val/test_labels.csv -> post-hoc audit at the very end")
    ap.add_argument("--harmonize", choices=["camera", "none"], default="camera")
    ap.add_argument("--tau", type=float, default=30, help="shrinkage for per-camera statistics")
    ap.add_argument("--latent", choices=["auto", "ae", "pca"], default="auto", help="latent used for clustering / latent-space detectors")
    ap.add_argument("--dims", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--n_seeds", type=int, default=3, help="HybridAE ensemble size (anomaly score averaged over seeds)")
    ap.add_argument("--epochs_conv", type=int, default=20)
    ap.add_argument("--epochs_hybrid", type=int, default=60)
    ap.add_argument("--patience_conv", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--k_min", type=int, default=3)
    ap.add_argument("--k_max", type=int, default=10)
    ap.add_argument("--time_budget_min", type=float, default=0, help="stop ConvAE training cleanly after N minutes; re-run to resume")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--no_tsne", action="store_true")
    ap.add_argument("--no_figs", action="store_true")
    return ap.parse_args()


def main():
    a = parse_args()
    set_seed()
    if a.threads:
        torch.set_num_threads(a.threads)
    base_cache_dir = a.cache_dir or os.path.join(a.root, "rfmid_outputs")
    # v1 keeps the historical cache paths byte-for-byte compatible. Every new
    # preprocessing variant gets a separate cache and output tree.
    variant_dir = a.preproc
    if a.preproc in ("e2", "v2"):
        variant_dir += "_maskpad"
    if a.resolution == "high":
        variant_dir += "_high"
    cache_dir = base_cache_dir if a.preproc == "v1" and a.resolution == "standard" else os.path.join(base_cache_dir, variant_dir)
    out_dir = a.out_dir or os.path.join(cache_dir, "opt")
    if a.preproc == "v1" and a.out_dir is None and os.path.isfile(os.path.join(out_dir, "rfmid_unsupervised_report.json")):
        # Preserve the historical E0 artifacts while keeping v1 the default
        # processing behavior for new runs.
        out_dir = os.path.join(base_cache_dir, "v1", "opt")
    protected = ("rfmid_unsupervised_report.json", "rfmid_predictions_opt.csv", "conv_ae_state.pt", "conv_ae_best.pt")
    if any(os.path.isfile(os.path.join(out_dir, name)) for name in protected) and not a.overwrite:
        raise FileExistsError(f"Refusing to overwrite existing experiment at {out_dir}; choose a new --out_dir or pass --overwrite")
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    budget = TimeBudget(a.time_budget_min)
    log(f"device={device}  preproc={a.preproc}  resolution={a.resolution}  harmonize={a.harmonize}  out={out_dir}")

    # ---- 1-2 data
    # The manifest describes immutable source rows/splits and is shared across
    # preprocessing variants; only derived image caches and outputs are versioned.
    man_p = os.path.join(base_cache_dir, "records_manifest.json")
    if os.path.exists(man_p):
        man = json.load(open(man_p, encoding="utf-8")); records, data_summary = man["records"], man["data_summary"]
    else:
        records, data_summary = discover_and_deduplicate(a.root)
        os.makedirs(cache_dir, exist_ok=True)
        json.dump(dict(records=records, data_summary=data_summary), open(man_p, "w", encoding="utf-8"))
    log(f"[1] {data_summary}")
    cache_name = "rfmid_preprocessed_cache.npz" if a.preproc == "v1" and a.resolution == "standard" else f"rfmid_preprocessed_cache_{variant_dir}.npz"
    rgb128, cv_feats, npz = prepare_dataset_cache(records, os.path.join(cache_dir, cache_name), preproc=a.preproc, resolution=a.resolution)
    splits = np.array([r["split"] for r in records])
    cams = np.array([f"{int(w)}x{int(h)}" for w, h in zip(cv_feats[:, 0], cv_feats[:, 1])])
    tr, va, te = splits == "train", splits == "val", splits == "test"
    log(f"[2] cameras: {dict(pd.Series(cams).value_counts())}")

    # ---- 3 masks + colour harmonisation
    masks = compute_fov_masks(rgb128)
    gains = None
    if a.harmonize == "camera":
        gains = colour_gains(rgb128, masks, cams, tr, a.tau)
        rgb128_h = apply_gains(rgb128, masks, cams, gains)
        log("[3] per-camera colour gains: " + ", ".join(f"{c}: {np.round(g, 3).tolist()}" for c, g in gains.items()))
    else:
        rgb128_h = rgb128 * masks[..., None]

    # ---- 4 embeddings
    emb_p = os.path.join(cache_dir, "mobilenetv2_embs.npy")
    if os.path.exists(emb_p):
        embs = np.load(emb_p)
    else:
        rgb224 = npz["rgb_384" if a.resolution == "high" else "rgb_224"]
        if gains is not None:
            m224 = compute_fov_masks(rgb224)
            rgb224 = apply_gains(rgb224, m224, cams, gains)
        embs = extract_mobilenet_embeddings(rgb224, device, batch_size=min(16, a.batch) if a.resolution == "high" else 64); np.save(emb_p, embs)
    assert len(embs) == len(records)
    log(f"[4] embeddings {embs.shape}")

    # ---- 5 ConvAE
    log("[5] ConvRetinalAE (FOV-masked loss)")
    conv_hist, conv_mse, conv_peak, conv_lat = train_conv_ae(rgb128_h, masks, splits, device, out_dir, a.epochs_conv,
                                                             a.batch, 1e-3, a.patience_conv, budget,
                                                             input_size=256 if a.resolution == "high" else 128)

    # ---- 6 HybridAE sweep + PCA baseline + ensemble
    log("[6] HybridFeatureAE width sweep vs PCA")
    x = build_fused_input(cv_feats, embs, conv_lat, cams, splits, a.harmonize == "camera", a.tau)
    sweep_rows, models = [], {}
    for d in a.dims:
        r2s = []
        for s in range(a.n_seeds):
            sd = SEED + s
            model, h, r2 = train_hybrid_ae(x, splits, d, sd, device, a.epochs_hybrid)
            models[(d, sd)] = (model, h)
            r2s.append(r2)
        r2_mean, r2_std = float(np.mean(r2s)), float(np.std(r2s))
        p = PCA(d, random_state=SEED).fit(x[tr])
        r2_pca = 1 - ((x[va] - p.inverse_transform(p.transform(x[va]))) ** 2).sum() / ((x[va] - x[tr].mean(0)) ** 2).sum()
        sweep_rows.append(dict(dim=d, ae_val_r2_mean=r2_mean, ae_val_r2_std=r2_std, pca_val_r2=float(r2_pca)))
        log(f"  dim={d:2d}  AE val R2={r2_mean:.4f} +/- {r2_std:.4f}  PCA val R2={r2_pca:.4f}")
    hsweep = pd.DataFrame(sweep_rows)
    best_r2 = float(hsweep.ae_val_r2_mean.max())
    dim = int(hsweep[hsweep.ae_val_r2_mean >= best_r2 - 0.01].dim.min())          # smallest adequate width (label-free)
    row = hsweep[hsweep.dim == dim].iloc[0]
    margin = float(best_r2 - row.ae_val_r2_mean)
    latent_kind = a.latent if a.latent != "auto" else ("ae" if row.ae_val_r2_mean >= row.pca_val_r2 + 0.01 else "pca")
    log(f"  -> width={dim} (margin={margin:.4f}); latent for clustering/latent detectors = {latent_kind.upper()} "
        f"(AE {row.ae_val_r2_mean:.3f} +/- {row.ae_val_r2_std:.3f} vs PCA {row.pca_val_r2:.3f})")

    ens_err, ens_lat = [], []
    for s in range(a.n_seeds):
        mdl, h = models[(dim, SEED + s)]
        e, z = hybrid_outputs(mdl, x, device)
        ens_err.append(np.log(e)); ens_lat.append(z)
        if s == 0:
            hyb_hist = h
    hybrid_err = np.exp(np.mean(ens_err, 0))                                      # seed-ensembled reconstruction error
    pca_fit = PCA(dim, random_state=SEED).fit(x[tr])
    z_pca_lat = pca_fit.transform(x)
    pca_err = ((x - pca_fit.inverse_transform(z_pca_lat)) ** 2).mean(1)
    z_latent = ens_lat[0] if latent_kind == "ae" else z_pca_lat

    # ---- 7 clustering etc.
    log("[7] clustering, stability, camera confound")
    res = run_unsupervised_ml(z_latent, splits, cams, range(a.k_min, a.k_max + 1), SEED, do_tsne=not a.no_tsne)
    k = res["best_k"]
    log(f"  selected k={k}; test silhouette={res['split_metrics']['test']['silhouette']:.3f}")
    stab = dict(kmeans_init_seed_ari=cluster_stability(res["z_norm"], tr, k))
    ae_lat_cl = []
    for z in ens_lat:                                   # does the AE latent re-cluster the same way after retraining?
        zs = (z - z[tr].mean(0)) / np.sqrt(z[tr].var(0).sum() / z.shape[1])
        ae_lat_cl.append(KMeans(k, n_init=10, random_state=SEED).fit(zs[tr]).predict(zs))
    stab["ae_retrain_seed_ari"] = float(np.mean([adjusted_rand_score(ae_lat_cl[i], ae_lat_cl[j])
                                                 for i in range(len(ae_lat_cl)) for j in range(i + 1, len(ae_lat_cl))])) if len(ae_lat_cl) > 1 else None
    stab["bootstrap_ari_at_k"] = float(res["sweep"].set_index("k").loc[k, "boot_ari"])
    # camera-confound ablation: same latent width WITHOUT any harmonisation (PCA, so no extra AE training)
    x_none = build_fused_input(cv_feats, embs, conv_lat, cams, splits, False, a.tau)
    z_none = PCA(dim, random_state=SEED).fit(x_none[tr]).transform(x_none)
    zn_none = (z_none - z_none[tr].mean(0)) / np.sqrt(z_none[tr].var(0).sum() / z_none.shape[1])
    cl_none = KMeans(k, n_init=20, random_state=SEED).fit(zn_none[tr]).predict(zn_none)
    nmi_cam = dict(harmonised=nmi(res["cluster_ids"], cams), harmonised_test=nmi(res["cluster_ids"][te], cams[te]),
                   no_harmonisation_same_k=nmi(cl_none, cams))
    log(f"  stability={stab}  NMI(cluster,camera)={nmi_cam}")

    # ---- 7b quality-adjusted clustering VARIANT (label-free). Reported next to the primary clustering, never swapped in:
    # the fused input is residualised on quality + camera covariates (ridge, train fit) before PCA / K-Means.
    base = pd.DataFrame(cv_feats, columns=CV_FEATURE_NAMES); base["camera"] = cams
    Qd = quality_design(base, tr)
    log_sharp = np.log(base["laplacian_var"].values + 1.0)
    x_res = x - Ridge(alpha=10.0).fit(Qd[tr], x[tr]).predict(Qd)
    z_q = PCA(dim, random_state=SEED).fit(x_res[tr]).transform(x_res)
    res_q = run_unsupervised_ml(z_q, splits, cams, range(a.k_min, a.k_max + 1), SEED, do_tsne=False)
    kq = res_q["best_k"]
    variants = {}
    for name, r_, z_, k_ in (("primary", res, z_latent, k), ("quality_adjusted", res_q, z_q, kq)):
        variants[name] = dict(k=k_, test_silhouette=r_["split_metrics"]["test"]["silhouette"],
                              kmeans_init_seed_ari=cluster_stability(r_["z_norm"], tr, k_),
                              bootstrap_ari=float(r_["sweep"].set_index("k").loc[k_, "boot_ari"]),
                              **quality_dependence(r_["cluster_ids"], log_sharp, cams, z_, Qd, tr, va))
    log("  cluster variants (label-free): " + json.dumps(variants, default=float))

    # ---- 8 master dataframe + anomaly scores
    df = pd.DataFrame(records).drop(columns=["orig_w", "orig_h"], errors="ignore")
    df = pd.concat([df, pd.DataFrame(cv_feats, columns=CV_FEATURE_NAMES)], axis=1)
    df["camera"] = cams
    df["cam_code"] = pd.Categorical(cams, categories=list(pd.Series(cams).value_counts().index)).codes   # 0 = most common camera
    raw = dict(conv_masked_mse=conv_mse, conv_peak_err=conv_peak, hybrid_recon_err=hybrid_err, pca_recon_err=pca_err,
               iso_forest=res["iso"], knn_dist=res["knn"])
    for n, v in raw.items():
        df[n] = v
    for n, v in build_anomaly_scores(df, raw, tr).items():
        df[n] = v
    thr = float(np.percentile(df.loc[tr, "combined_anomaly_rz"], 95))
    df["flagged"] = df["combined_anomaly_rz"] > thr
    df["cluster_id"], df["centroid_dist"] = res["cluster_ids"], res["centroid_dist"]
    df["cluster_id_qresid"] = res_q["cluster_ids"]
    df["gmm_cluster"], df["gmm_confidence"] = res["gmm_cluster"], res["gmm_prob"]
    df["tsne_1"], df["tsne_2"] = res["tsne"][:, 0], res["tsne"][:, 1]
    corr = pd.DataFrame({n: df[f"rz_{n}"] for n in DETECTORS}).corr(method="spearman")

    # ---- 9 freeze: CSV, figures, JSON report  (all label-free)
    df.to_csv(os.path.join(out_dir, "rfmid_predictions_opt.csv"), index=False)
    np.save(os.path.join(out_dir, "latent_used.npy"), z_latent)
    if not a.no_figs:
        save_eda_figure(df, os.path.join(out_dir, "fig1_dataset_eda.png"))
        save_cv_examples_figure(records, os.path.join(out_dir, "fig2_cv_preprocessing.png"))
        save_training_curves(conv_hist, hyb_hist, os.path.join(out_dir, "fig3_training_curves.png"))
        save_k_and_camera_figure(res, cams, nmi_cam["no_harmonisation_same_k"], os.path.join(out_dir, "fig4_k_selection_camera.png"))
        if not a.no_tsne:
            save_latent_figure(res, df, os.path.join(out_dir, "fig5_latent_tsne.png"))
        save_exemplars_figure(rgb128, df, os.path.join(out_dir, "fig6_exemplars_anomalies.png"))
    profile = {int(c): dict(count=int(len(g)), top_camera=g["camera"].mode().iloc[0],
                            camera_mix={kk: round(float(v), 3) for kk, v in g["camera"].value_counts(normalize=True).items()},
                            mean_red_green=round(float(g.red_green_ratio.mean()), 3), mean_laplacian_var=round(float(g.laplacian_var.mean()), 2),
                            mean_tophat_p99=round(float(g.tophat_p99.mean()), 4), mean_blackhat_p99=round(float(g.blackhat_p99.mean()), 4),
                            mean_anomaly_rz=round(float(g.combined_anomaly_rz.mean()), 3)) for c, g in df.groupby("cluster_id")}
    flag_rates = {s: float(df.loc[df.split == s, "flagged"].mean()) for s in ("train", "val", "test")}
    flag_rates.update({c: float(df.loc[df.camera == c, "flagged"].mean()) for c in np.unique(cams)})
    report = dict(config=vars(a), labels_used_for_design=False, data_summary=data_summary, latent=dict(kind=latent_kind, dim=dim),
                  conv_ae=dict(best_val_loss=float(min(conv_hist["val_loss"])), epochs_run=len(conv_hist["val_loss"]),
                               masked_mse_by_split={s: float(df.loc[df.split == s, "conv_masked_mse"].mean()) for s in ("train", "val", "test")}),
                  hybrid_sweep=hsweep.to_dict("records"), chosen_dim=dim, margin=margin,
                  k_selection=res["sweep"].to_dict("records"), best_k=k,
                  split_metrics=res["split_metrics"], stability=stab, nmi_cluster_camera=nmi_cam, cluster_profiles=profile,
                  cluster_variants=variants,
                  detector_spearman=corr.round(3).to_dict(), flag_threshold_train_p95=thr, flag_rates=flag_rates,
                  pca_top5_var=[round(float(v), 4) for v in res["pca_var"][:5]], runtime_min=round((time.time() - T_START) / 60, 1))
    json.dump(report, open(os.path.join(out_dir, "rfmid_unsupervised_report.json"), "w"), indent=2, default=float)
    log("[9] label-free outputs frozen on disk.")

    # ---- 10 labels (post hoc, once, after the freeze)
    if a.labels_dir:
        log("[10] reading labels for the post-hoc audit (read-only; nothing feeds back)")
        rep = posthoc_label_audit(df, a.labels_dir, out_dir)
        t = rep["headline_test"]
        log(f"  TEST AUROC vs Disease_Risk: combined={t['combined_anomaly_rz']['auroc']:.3f} "
            f"qadj={t['combined_anomaly_qadj']['auroc']:.3f} sharpness-only={t['sharpness_only (-laplacian_var)']['auroc']:.3f}")
        log("  cluster NMI(Disease_Risk) primary=%.3f  quality-adjusted=%.3f" % (rep['cluster']['cluster_id']['nmi_disease_risk'], rep['cluster']['cluster_id_qresid']['nmi_disease_risk']))
    log("Done.")


if __name__ == "__main__":
    main()
