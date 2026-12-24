#!/usr/bin/env python3
"""Create verified E0-E7 preprocessing comparison tables and figures.

Reads only frozen outputs from the unsupervised pipeline and supervised_track.py.
Labels are read only from those already-frozen post-hoc outputs.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import cv2
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="E:/PENDRIVE")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    root = Path(a.root)
    out = Path(a.out) if a.out else root / "rfmid_outputs" / "preproc_comparison"
    out.mkdir(parents=True, exist_ok=True)
    names = [("E0 v1", ""), ("E1 sharpness", "e1"), ("E2 illumination", "e2_maskpad"),
             ("E3 morphology", "e3"), ("E4 v2 combined", "v2_maskpad"),
             ("E5 v2 + high resolution", "v2_maskpad_high")]
    rows = []
    for label, variant in names:
        base = root / "rfmid_outputs" / variant
        if not variant:
            base = root / "rfmid_outputs"
            unsup = base / "opt"
            sup = unsup / "sup_emb_noleak"
            cache = base / "rfmid_preprocessed_cache.npz"
        else:
            unsup = base / "opt"
            sup = unsup / "sup_emb_noleak"
            cache = base / f"rfmid_preprocessed_cache_{variant}.npz"
        report = read_json(unsup / "rfmid_unsupervised_report.json")
        headline = pd.read_csv(unsup / "posthoc_headline_auroc.csv")
        test = headline[headline.split == "test"].set_index("score")
        s = read_json(sup / "summary.json")
        ladder = pd.read_csv(sup / "shortcut_ladder.csv")
        lr = ladder[ladder.model == "lr"].set_index("features")
        held = pd.read_csv(sup / "camera_heldout.csv")
        he = held[held.features == "quality+emb"] if "quality+emb" in set(held.features) else held.iloc[0:0]
        pred = pd.read_csv(unsup / "rfmid_predictions_opt.csv")
        emb_path = base / "mobilenetv2_embs.npy"
        emb = np.load(emb_path)
        tr = pred.split.values == "train"; te = pred.split.values == "test"
        camera_scores = {}
        for feature_name, X in [("embedding", emb),
                                ("quality", pred[["laplacian_var", "sobel_energy", "clahe_std", "r_mean", "g_mean", "b_mean"]].values)]:
            scaler = StandardScaler().fit(X[tr])
            clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42).fit(scaler.transform(X[tr]), pred.camera.values[tr])
            pr = clf.predict(scaler.transform(X[te]))
            camera_scores[feature_name] = balanced_accuracy_score(pred.camera.values[te], pr)
        primary = report["cluster_variants"]["primary"]
        qadj = report["cluster_variants"]["quality_adjusted"]
        rows.append({
            "experiment": label,
            "n_test": report["data_summary"]["split_counts"]["test"],
            "selected_k": report["best_k"],
            "test_silhouette": report["split_metrics"]["test"]["silhouette"],
            "cluster_bootstrap_ari": report["stability"]["bootstrap_ari_at_k"],
            "camera_nmi": report["nmi_cluster_camera"]["harmonised_test"],
            "sharpness_eta2": primary["eta2_sharpness"],
            "quality_adjusted_eta2": qadj["eta2_sharpness"],
            "reconstruction_error": report["conv_ae"]["masked_mse_by_split"]["test"],
            "anomaly_auroc_raw": float(test.loc["combined_anomaly_rz", "auroc"]),
            "anomaly_auroc_raw_ci_low": float(test.loc["combined_anomaly_rz", "lo"]),
            "anomaly_auroc_raw_ci_high": float(test.loc["combined_anomaly_rz", "hi"]),
            "anomaly_auroc_qadj": float(test.loc["combined_anomaly_qadj", "auroc"]),
            "anomaly_auroc_qadj_ci_low": float(test.loc["combined_anomaly_qadj", "lo"]),
            "anomaly_auroc_qadj_ci_high": float(test.loc["combined_anomaly_qadj", "hi"]),
            "sharpness_only_auroc": float(test.loc["sharpness_only (-laplacian_var)", "auroc"]),
            "quality_only_auroc": float(lr.loc["quality", "test_auroc"]),
            "embedding_only_auroc": float(lr.loc["emb", "test_auroc"]),
            "quality_embedding_auroc": float(s["best_by_val"]["test_auroc"]),
            "quality_embedding_auroc_ci_low": float(s["best_by_val"]["ci"][0]),
            "quality_embedding_auroc_ci_high": float(s["best_by_val"]["ci"][1]),
            "per_disease_macro_auroc": s["per_disease_macro_auroc"],
            "per_disease_macro_auprc": s["per_disease_macro_ap"],
            "best_within_camera_auroc": s["best_camera_stratified_test_auroc"],
            "held_out_camera_mean_auroc_quality_embedding": float(he.auroc.mean()) if len(he) else float("nan"),
            "camera_balanced_accuracy_embedding": camera_scores["embedding"],
            "camera_balanced_accuracy_quality": camera_scores["quality"],
        })
    # E0 and E1/E4 camera-wise sharpness distributions, based on source-derived caches.
    manifest = read_json(root / "rfmid_outputs" / "records_manifest.json")["records"]
    cameras = np.array([f"{Path(r['path']).parent.name}" for r in manifest])
    # Resolve camera names from original image dimensions stored as features.
    camera_by_variant = {}
    for _, variant in names:
        cdir = root / "rfmid_outputs" / variant if variant else root / "rfmid_outputs"
        cache = cdir / ("rfmid_preprocessed_cache.npz" if not variant else f"rfmid_preprocessed_cache_{variant}.npz")
        with np.load(cache) as d:
            f = d["cv_feats"]
        camera_by_variant[variant] = (f[:, 15], np.array([f"{int(w)}x{int(h)}" for w, h in f[:, :2]]), f[:, :2])
    # Label-free shortcut audit: camera eta-squared and correlation with the
    # source-to-feature downsampling factor, before and after fixed-scale sharpness.
    for row, variant in zip(rows, [v for _, v in names]):
        sharp, cams, dims = camera_by_variant[variant]
        grand = float(np.mean(sharp))
        ss_total = float(np.sum((sharp - grand) ** 2))
        ss_camera = sum(float(np.sum(cams == c)) * (float(np.mean(sharp[cams == c])) - grand) ** 2
                        for c in np.unique(cams))
        target = 512 if variant in ("e1", "v2_maskpad", "v2_maskpad_high") else 224
        downsample = np.maximum(dims[:, 0], dims[:, 1]) / target
        row["sharpness_camera_eta2"] = ss_camera / ss_total if ss_total else float("nan")
        row["sharpness_downsample_spearman"] = float(spearmanr(sharp, downsample).statistic)
    comp = pd.DataFrame(rows)
    comp.to_csv(out / "e0_e5_comparison.csv", index=False)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for ax, variants, title in [(axs[0], ["", "e1"], "Fixed-scale sharpness"),
                                (axs[1], ["", "v2_maskpad"], "Combined v2 sharpness")]:
        cams = sorted(set(camera_by_variant[""][1]))
        vals, labs, colors = [], [], []
        for c in cams:
            for v in variants:
                x, cs, _dims = camera_by_variant[v]
                vals.append(np.log1p(x[cs == c])); labs.append(c.replace("x", "×") + ("\nv1" if not v else "\n" + v))
        parts = ax.violinplot(vals, showmedians=True, showextrema=False)
        for i, body in enumerate(parts["bodies"]):
            body.set_facecolor("#3b6fb6" if i % 2 == 0 else "#d17b37")
            body.set_alpha(.72)
        ax.set_xticks(range(1, len(labs) + 1), labs)
        ax.set_ylabel("log(1 + Laplacian variance)")
        ax.set_title(title)
        ax.grid(axis="y", alpha=.25)
    fig.suptitle("Camera-wise sharpness distributions", fontsize=14)
    fig.savefig(out / "camera_sharpness_v1_v2.png", dpi=300)
    plt.close(fig)

    # Per-camera luminance distributions expose shifts caused by illumination
    # normalization without using disease labels.
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True, constrained_layout=True)
    v1_l = None
    with np.load(root / "rfmid_outputs" / "rfmid_preprocessed_cache.npz") as d:
        v1_l = d["cv_feats"][:, 10]
    lvals = {}
    for v in ["", "e2_maskpad", "v2_maskpad"]:
        cdir = root / "rfmid_outputs" / v if v else root / "rfmid_outputs"
        cp = cdir / ("rfmid_preprocessed_cache.npz" if not v else f"rfmid_preprocessed_cache_{v}.npz")
        with np.load(cp) as d:
            f = d["cv_feats"]
        lvals[v] = (f[:, 10], np.array([f"{int(w)}x{int(h)}" for w, h in f[:, :2]]))
    colors = {"": "#3b6fb6", "e2_maskpad": "#d17b37", "v2_maskpad": "#588c63"}
    for ax, camera in zip(axs, sorted(np.unique(lvals[""][1]))):
        for variant in ["", "e2_maskpad", "v2_maskpad"]:
            z, cams = lvals[variant]
            ax.hist(z[cams == camera], bins=24, density=True, histtype="step", linewidth=1.8,
                    color=colors[variant], label=("v1" if not variant else variant))
        ax.set_title(camera.replace("x", "×")); ax.set_xlabel("Mean normalized L* (0–1)")
        ax.grid(alpha=.2)
    axs[0].set_ylabel("Density"); axs[-1].legend(frameon=False)
    fig.suptitle("Illumination distributions by camera", fontsize=13)
    fig.savefig(out / "illumination_distributions.png", dpi=300)
    plt.close(fig)

    # Frozen ablation metric comparison.
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.6), constrained_layout=True)
    x = np.arange(len(comp)); labels = [r[0] for r in names]
    for col, key, title, color in [(0, "quality_embedding_auroc", "Supervised quality + embedding AUROC", "#3b6fb6"),
                                   (1, "anomaly_auroc_raw", "Unsupervised anomaly AUROC", "#d17b37"),
                                   (2, "camera_nmi", "Test cluster-camera NMI", "#588c63")]:
        axs[col].bar(x, comp[key], color=color, alpha=.85)
        axs[col].set_xticks(x, labels, rotation=35, ha="right")
        axs[col].set_title(title)
        axs[col].grid(axis="y", alpha=.25)
    fig.suptitle("Preprocessing and resolution ablations (test metrics reported post hoc)", fontsize=14)
    fig.savefig(out / "e0_e5_ablation_metrics.png", dpi=300)
    plt.close(fig)

    # Supervised-only extensions E6/E7, each compared with the same E5 features.
    extension_rows = []
    extension_paths = [("E5 high resolution", root / "rfmid_outputs/v2_maskpad_high/opt/sup_emb_noleak"),
                       ("E6 + pathology candidates", root / "rfmid_outputs/e6_pathology_maskpad/supervised_noleak"),
                       ("E7 + artefact scores", root / "rfmid_outputs/e7_artefact_maskpad/supervised_noleak")]
    for label, folder in extension_paths:
        s = read_json(folder / "summary.json")
        lad = pd.read_csv(folder / "shortcut_ladder.csv")
        lr = lad[lad.model == "lr"].set_index("features")
        held = pd.read_csv(folder / "camera_heldout.csv")
        hname = "quality+emb" if "quality+emb" in set(held.features) else held.features.iloc[0]
        extension_rows.append({"experiment": label, "selected_features": s["best_by_val"]["features"],
                               "selected_test_auroc": s["best_by_val"]["test_auroc"],
                               "selected_test_ci_low": s["best_by_val"]["ci"][0],
                               "selected_test_ci_high": s["best_by_val"]["ci"][1],
                               "quality_only_test_auroc": lr.loc["quality", "test_auroc"],
                               "embedding_only_test_auroc": lr.loc["emb", "test_auroc"],
                               "pathology_only_test_auroc": lr.loc["pathology_candidates", "test_auroc"] if "pathology_candidates" in lr.index else np.nan,
                               "artefact_only_test_auroc": lr.loc["artefact_scores", "test_auroc"] if "artefact_scores" in lr.index else np.nan,
                               "per_disease_macro_auroc": s["per_disease_macro_auroc"],
                               "per_disease_macro_auprc": s["per_disease_macro_ap"],
                               "held_out_camera_mean_auroc": float(held[held.features == hname].auroc.mean())})
    extcomp = pd.DataFrame(extension_rows)
    extcomp.to_csv(out / "e5_e7_extension_comparison.csv", index=False)

    # Comparable, reproducible cluster view for the baseline and corrected
    # combined runs. The final corrected runs skipped t-SNE, so project their
    # saved latent vectors with a train-fit PCA instead of plotting zero coords.
    from sklearn.decomposition import PCA
    cluster_variants = [
        ("E0 v1", root / "rfmid_outputs" / "opt"),
        ("E4 v2", root / "rfmid_outputs" / "v2_maskpad" / "opt"),
        ("E5 v2 high-res", root / "rfmid_outputs" / "v2_maskpad_high" / "opt"),
    ]
    fig, axs = plt.subplots(len(cluster_variants), 2, figsize=(12, 15), constrained_layout=True)
    cam_order = ["2048x1536", "2144x1424", "4288x2848"]
    cam_colors = {c: plt.get_cmap("Set1")(i) for i, c in enumerate(cam_order)}
    for row_i, (title, run_dir) in enumerate(cluster_variants):
        pred = pd.read_csv(run_dir / "rfmid_predictions_opt.csv")
        z = np.load(run_dir / "latent_used.npy")
        tr = pred.split.values == "train"
        coords = PCA(n_components=2, random_state=42).fit(z[tr]).transform(z)
        for cluster in sorted(pred.cluster_id.unique()):
            m = pred.cluster_id.values == cluster
            axs[row_i, 0].scatter(coords[m, 0], coords[m, 1], s=7, alpha=.48, label=f"Cluster {cluster}")
        axs[row_i, 0].set_title(f"{title}: selected clusters")
        axs[row_i, 0].legend(markerscale=2, fontsize=8)
        for camera in cam_order:
            m = pred.camera.values == camera
            axs[row_i, 1].scatter(coords[m, 0], coords[m, 1], s=7, alpha=.48,
                                  color=cam_colors[camera], label=camera)
        axs[row_i, 1].set_title(f"{title}: camera group")
        axs[row_i, 1].legend(markerscale=2, fontsize=8)
        for ax in axs[row_i]:
            ax.set_xlabel("Train-fit PCA 1")
            ax.set_ylabel("Train-fit PCA 2")
            ax.grid(alpha=.15)
    fig.suptitle("Latent-space clusters and camera composition (PCA projection)", fontsize=14)
    fig.savefig(out / "cluster_pca_comparison.png", dpi=220)
    plt.close(fig)

    # Representative images and actual illumination/morphology transformations.
    rec = manifest[0]
    original = cv2.imread(rec["path"])
    roi, mask, _ = __import__("train_rfmid_unsupervised").crop_fundus_roi(original, 224)
    rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    norm = __import__("train_rfmid_unsupervised").illumination_normalize(roi, mask)
    green = roi[:, :, 1]
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(green)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    th0 = cv2.morphologyEx(clahe, cv2.MORPH_TOPHAT, kernel)
    th1, bh1, mm = __import__("train_rfmid_unsupervised").mask_aware_morphology(clahe, mask, kernel)
    panels = [(rgb, "Original ROI"), (cv2.cvtColor(norm, cv2.COLOR_BGR2RGB), "Illumination normalized"),
              (th0, "Top-hat: conventional"), (th1, "Top-hat: mask-aware"),
              (bh1, "Black-hat: mask-aware"), (mm.astype(np.uint8) * 255, "Valid morphology mask (eroded 7 px)")]
    fig, axs = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)
    for ax, (im, title) in zip(axs.flat, panels):
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
        ax.set_title(title); ax.axis("off")
    fig.savefig(out / "preprocessing_examples.png", dpi=300)
    plt.close(fig)

    print(comp.round(4).to_string(index=False))
    print(extcomp.round(4).to_string(index=False))
    print(f"Wrote verified comparison artifacts to {out}")


if __name__ == "__main__":
    main()
