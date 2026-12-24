#!/usr/bin/env python3
"""Label-free, candidate-level retinal structure features for the E6 ablation.

All lesion/landmark outputs are heuristic candidates, not clinical diagnoses.
Features are computed from original-image-derived 384 px crops in the high
resolution cache. No disease labels enter this script.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter


def _vesselness(green, mask, scales=(1.0, 2.0, 3.0)):
    x = 1.0 - green.astype(np.float32) / 255.0  # retinal vessels are dark
    response = np.zeros_like(x)
    for sigma in scales:
        hxx = gaussian_filter(x, sigma, order=(0, 2)) * sigma ** 2
        hyy = gaussian_filter(x, sigma, order=(2, 0)) * sigma ** 2
        hxy = gaussian_filter(x, sigma, order=(1, 1)) * sigma ** 2
        tr = hxx + hyy
        d = np.sqrt(np.maximum((hxx - hyy) ** 2 + 4 * hxy ** 2, 0))
        l1, l2 = (tr - d) / 2, (tr + d) / 2
        small, large = np.minimum(np.abs(l1), np.abs(l2)), np.maximum(np.abs(l1), np.abs(l2))
        rb = small / (large + 1e-8)
        strength = np.sqrt(l1 * l1 + l2 * l2)
        v = (1 - np.exp(-(rb ** 2) / (2 * 0.5 ** 2))) * np.exp(-(strength ** 2) / (2 * 0.25 ** 2))
        v *= (l2 < 0)
        response = np.maximum(response, v.astype(np.float32))
    response *= mask
    return response


def extract_candidates(rgb, mask):
    mask = (mask > 0).astype(np.uint8)
    green = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    valid = mask.astype(bool)
    h, w = green.shape
    v = _vesselness(green, valid)
    morph = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    top = cv2.morphologyEx(green, cv2.MORPH_TOPHAT, morph).astype(np.float32) / 255
    black = cv2.morphologyEx(green, cv2.MORPH_BLACKHAT, morph).astype(np.float32) / 255
    # Candidate thresholds are per-image quantiles, used only to summarize
    # locations and burden; they are not learned or optimized against labels.
    bthr, dthr = np.quantile(top[valid], .995), np.quantile(black[valid], .995)
    bright, dark = (top >= bthr) & valid, (black >= dthr) & valid
    yy, xx = np.indices((h, w), dtype=np.float32)
    cx, cy = (w - 1) / 2, (h - 1) / 2
    quadrants = [(xx < cx, yy < cy), (xx >= cx, yy < cy), (xx < cx, yy >= cy), (xx >= cx, yy >= cy)]
    feats = {
        "vesselness_mean": float(v[valid].mean()), "vesselness_p95": float(np.quantile(v[valid], .95)),
        "vessel_density_gt_0_05": float((v[valid] > .05).mean()),
        "bright_candidate_density": float(bright.sum() / max(valid.sum(), 1)),
        "bright_candidate_intensity_p99": float(np.quantile(top[valid], .99)),
        "dark_candidate_density": float(dark.sum() / max(valid.sum(), 1)),
        "dark_candidate_intensity_p99": float(np.quantile(black[valid], .99)),
    }
    for name, candidates in [("bright", bright), ("dark", dark)]:
        for i, (qx, qy) in enumerate(quadrants):
            feats[f"{name}_density_q{i + 1}"] = float((candidates & qx & qy).sum() / max((valid & qx & qy).sum(), 1))
    # Landmark cues are intentionally weak heuristics. Restrict windows to the
    # valid mask and return normalized candidate coordinates plus contrast.
    area = cv2.blur(green.astype(np.float32) * mask, (41, 41)) / np.maximum(cv2.blur(mask.astype(np.float32), (41, 41)), 1e-3)
    peripheral = ((xx - cx) ** 2 + (yy - cy) ** 2) > (0.18 * min(h, w)) ** 2
    od_score = np.where(peripheral & valid, area, -1)
    oy, ox = np.unravel_index(int(od_score.argmax()), od_score.shape)
    mac_region = ((xx - cx) ** 2 + (yy - cy) ** 2) < (0.38 * min(h, w)) ** 2
    ma_score = np.where(mac_region & valid, area, 256)
    my, mx = np.unravel_index(int(ma_score.argmin()), ma_score.shape)
    feats.update({"optic_disc_candidate_x": float(ox / w), "optic_disc_candidate_y": float(oy / h),
                  "optic_disc_candidate_contrast": float(max(od_score[oy, ox] - np.median(green[valid]), 0) / 255),
                  "macula_candidate_x": float(mx / w), "macula_candidate_y": float(my / h),
                  "macula_candidate_contrast": float(max(np.median(green[valid]) - ma_score[my, mx], 0) / 255)})
    return feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="E:/PENDRIVE")
    ap.add_argument("--cache", default=None, help="E5 high-resolution NPZ cache")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    root = Path(a.root)
    cache = Path(a.cache) if a.cache else root / "rfmid_outputs/v2_maskpad_high/rfmid_preprocessed_cache_v2_maskpad_high.npz"
    out = Path(a.out) if a.out else root / "rfmid_outputs/v2_maskpad_high/pathology_candidate_features.csv"
    man = json.loads((root / "rfmid_outputs/records_manifest.json").read_text(encoding="utf-8"))["records"]
    with np.load(cache) as d:
        images = d["rgb_384"]
    masks = __import__("train_rfmid_unsupervised").compute_fov_masks(images)
    rows = []
    for i, image in enumerate(images):
        rows.append(extract_candidates(image, masks[i]))
        if (i + 1) % 500 == 0:
            print(f"processed {i + 1}/{len(images)}", flush=True)
    df = pd.DataFrame(rows)
    df.insert(0, "image_id", [r["image_id"] for r in man])
    df.insert(0, "split", [r["split"] for r in man])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {len(df)} label-free candidate rows: {out}")


if __name__ == "__main__":
    main()
