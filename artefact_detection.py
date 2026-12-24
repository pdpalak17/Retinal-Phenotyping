#!/usr/bin/env python3
"""Label-free artefact scores and train-only p95 flags for the E7 ablation."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def score_image(rgb, mask):
    m = mask > 0
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    value, sat = hsv[..., 2], hsv[..., 1]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    yy, xx = np.indices((h, w))
    cy, cx = (h - 1) / 2, (w - 1) / 2
    rad = np.sqrt(((xx - cx) / max(cx, 1)) ** 2 + ((yy - cy) / max(cy, 1)) ** 2)
    periphery = m & (rad > .72)
    means = rgb[m].astype(np.float32).mean(0) + 1e-6
    cast = float((means.max() - means.min()) / means.sum())
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    edge = m & (rad > .86)
    inner = m & (rad < .65)
    return {
        "flare_reflection_score": float(np.mean((value[m] > 245) & (sat[m] < 45))),
        "peripheral_reflection_score": float(np.mean((value[periphery] > 235) & (sat[periphery] < 60))) if periphery.any() else 0.0,
        "color_cast_score": cast,
        "overexposure_score": float(np.mean(value[m] > 250)),
        "underexposure_score": float(np.mean(value[m] < 18)),
        "blur_score": float(1.0 / max(np.log1p(cv2.Laplacian(gray, cv2.CV_32F)[m].var()), 1e-6)),
        "boundary_artifact_score": float(grad[edge].mean() / (grad[inner].mean() + 1e-6)) if edge.any() and inner.any() else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="E:/PENDRIVE")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--pred", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    root = Path(a.root)
    out = Path(a.out) if a.out else root / "rfmid_outputs/v2_maskpad_high/artefact_features.csv"
    manifest = json.loads((root / "rfmid_outputs/records_manifest.json").read_text(encoding="utf-8"))["records"]
    pred_path = Path(a.pred) if a.pred else root / "rfmid_outputs/v2_maskpad_high/opt/rfmid_predictions_opt.csv"
    cache_path = Path(a.cache) if a.cache else root / "rfmid_outputs/v2_maskpad_high/rfmid_preprocessed_cache_v2_maskpad_high.npz"
    preds = pd.read_csv(pred_path)
    with np.load(cache_path) as d:
        images = d["rgb_384"]
    masks = __import__("train_rfmid_unsupervised").compute_fov_masks(images)
    rows = [score_image(im, masks[i]) for i, im in enumerate(images)]
    df = pd.DataFrame(rows)
    df.insert(0, "image_id", [r["image_id"] for r in manifest])
    df.insert(0, "split", [r["split"] for r in manifest])
    thresholds = {}
    tr = df.split.values == "train"
    for col in [c for c in df.columns if c.endswith("_score")]:
        thresholds[col] = float(df.loc[tr, col].quantile(.95))
        df[col.replace("_score", "_flag")] = df[col] > thresholds[col]
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    cams = preds.camera.values
    summary = {"label_free": True, "threshold_rule": "training split 95th percentile per score",
               "thresholds": thresholds, "flag_rates_by_split": {}, "flag_rates_by_camera": {}}
    flags = [c for c in df.columns if c.endswith("_flag")]
    summary["flag_rates_by_split"] = {s: {f: float(df.loc[df.split == s, f].mean()) for f in flags}
                                      for s in ["train", "val", "test"]}
    summary["flag_rates_by_camera"] = {c: {f: float(df.loc[cams == c, f].mean()) for f in flags}
                                       for c in np.unique(cams)}
    (out.parent / "artefact_flag_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
