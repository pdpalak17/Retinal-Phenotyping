"""Generate the final 300-DPI figure suite in screening_anomaly/figures/.

Reads only saved results CSVs/JSONs and locked cached predictions (.cache/).
Zero retraining, zero model/threshold changes, zero image IDs.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_curve, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_metadata_and_labels, load_variant_arrays

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

C_BASE = "#6c7a89"
C_BLUE = "#2a6fb0"
C_TEAL = "#1f8a70"
C_ORANGE = "#d17b37"
C_RED = "#c0392b"
C_PURPLE = "#6c5ce7"


def _load_messidor2_eval(val_dir: Path, cache_dir: Path):
    ms = np.load(cache_dir / "messidor2_locked_scores.npz", allow_pickle=True)
    fnames = [str(x).lower() for x in ms["filenames"]]
    gdf = pd.read_csv(val_dir / "messidor_data.csv")
    gdf["fl"] = gdf["image_id"].astype(str).str.strip().str.lower()
    m = pd.DataFrame({"fl": fnames}).merge(gdf, on="fl", how="left")
    valid = (m["adjudicated_gradable"].fillna(0).values == 1) & m["adjudicated_dr_grade"].notna().values
    y_ref = (m.loc[valid, "adjudicated_dr_grade"].values >= 2).astype(int)
    y_any = (m.loc[valid, "adjudicated_dr_grade"].values >= 1).astype(int)
    return ms, valid, y_ref, y_any


def fig1_pipeline_diagram(fig_dir: Path):
    fig, ax = plt.subplots(figsize=(13.2, 6.2), dpi=300)
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#f4f7fb", ec="#2a6fb0"):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.4
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=9.0, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + (h - 0.38) / 2, body, ha="center", va="center", fontsize=7.9, color="#222222")

    def arrow(x1, y1, x2, y2, col="#444444", rad=0.0):
        conn = f"arc3,rad={rad}" if rad != 0.0 else "arc3,rad=0.0"
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", lw=1.35, color=col,
                                    connectionstyle=conn))

    ax.text(6.6, 5.9, "Leak-Free Retinal Screening & Normal-Only Anomaly Pipeline",
            ha="center", va="center", fontsize=12.5, fontweight="bold")

    # Top row (y=3.95..5.45)
    box(0.25, 3.95, 2.55, 1.50, "1. RFMiD Splits",
        "3,170 unique images (0 MD5 dup.)\nTrain: 1,905 (394 norm / 1,511 dis)\nVal: 634 (132 norm / 502 dis)\nTest: 631 (127 norm / 504 dis)",
        fc="#eef4fa", ec=C_BLUE)
    box(3.20, 3.95, 3.05, 1.50, "2. E5 Preprocessing",
        "Per-image FOV ROI crop (384 px)\nFOV-reflected illum. norm (sigma=48)\n512 px source-scale sharpness\nMask-aware morphology (20 feats)",
        fc="#eef4fa", ec=C_BLUE)
    arrow(2.90, 4.70, 3.12, 4.70)

    box(6.70, 3.95, 3.10, 1.50, "3A. Screening Track",
        "S0: Frozen MNv2 + Q (LR, C tuned)\nS1-S3: Harm, Partial FT, CamAug\nS4: DANN + CamAug (lam tuned)\nLOCO: fit/tune strictly on train cams",
        fc="#edf7f3", ec=C_TEAL)
    arrow(6.34, 4.70, 6.62, 4.70, C_TEAL)

    # Middle row (y=2.05..3.55)
    box(6.70, 2.05, 3.10, 1.50, "3B. Anomaly (Normal-Only)",
        "Fit strictly on 394 normal train imgs\nBaselines E0-E5 (ConvAE+HybridAE)\nA1-A3: MNv2 kNN/Mahal/PatchCore\nA4: Retinal DINOv2 (no RFMiD overlap)",
        fc="#fdf5ed", ec=C_ORANGE)
    arrow(4.72, 3.86, 6.62, 2.80, C_ORANGE)

    # Right column: Validation Lock (placed far right, clear path down to bottom row)
    box(10.30, 2.55, 2.65, 2.90, "4. Validation Lock",
        "Locked on RFMiD Val ONLY:\n• Screening: S4_dann_ft\n• LOCO: S4_dann_qe\n• Anomaly: A4d PatchCore\n\nThresholds fixed at\n95% Val Sensitivity\n(No test/external tuning)",
        fc="#f7f4fb", ec=C_PURPLE)
    arrow(9.88, 4.70, 10.22, 4.35, C_TEAL)
    arrow(9.88, 2.80, 10.22, 3.45, C_ORANGE)

    # Bottom row (y=0.25..1.55) with clean route from Validation Lock below 3B
    box(0.25, 0.25, 5.75, 1.30, "5A. Internal Test Evaluation (RFMiD, n = 631)",
        "AUROC, AP, Sens, Spec, PPV, NPV, Calibration, Paired Diffs\nOverall & Per-Camera (2048x1536, 2144x1424, 4288x2848)\n95% Stratified Image-Level Bootstrap CIs (no patient IDs)",
        fc="#f5f6f8", ec="#34495e")
    box(6.45, 0.25, 6.50, 1.30, "5B. External Test-Only (Messidor-2, n = 1,744 / 874 pts)",
        "0 MD5 overlap; 4 ungradable excluded; frozen models & thresholds\nPrimary: Referable DR >= 2 (26.2%) | Secondary: Any DR >= 1 (41.7%)\n95% Patient-Cluster Bootstrap CIs (paired eyes via messidor-2.csv)",
        fc="#fdf2f2", ec=C_RED)

    # Route arrows cleanly through the open y=1.6..2.0 corridor below 3B
    arrow(10.85, 2.47, 5.60, 1.62, "#34495e", rad=-0.08)
    arrow(11.80, 2.47, 10.50, 1.62, C_RED)

    fig.savefig(fig_dir / "fig1_pipeline_diagram.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig2_roc_pr_curves(root: Path, cache_dir: Path, fig_dir: Path):
    meta = load_metadata_and_labels(root)
    te = meta["split"].values == "test"
    y_rf = meta["Disease_Risk"].values.astype(int)[te]
    scr = torch.load(cache_dir / "screening_step3_preds.pt", weights_only=False)
    anom = torch.load(cache_dir / "anomaly_step3_preds.pt", weights_only=False)

    res_rf_s = pd.read_csv(root / "screening_anomaly/results/screening_step3_test.csv").set_index("run")
    res_rf_a = pd.read_csv(root / "screening_anomaly/results/anomaly_step3_test.csv")

    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.7), dpi=300, constrained_layout=True)

    rf_curves = [
        ("S0_frozen_qe", scr["S0_frozen_qe"]["s_te"], float(res_rf_s.loc["S0_frozen_qe", "auroc"]),
         float(res_rf_s.loc["S0_frozen_qe", "ap"]), C_BASE, "--"),
        ("S4_dann_ft (Sel. Scr)", scr["S4_dann_ft"]["s_te"], float(res_rf_s.loc["S4_dann_ft", "auroc"]),
         float(res_rf_s.loc["S4_dann_ft", "ap"]), C_BLUE, "-"),
        ("S4_dann_qe (All-Cam)", scr["S4_dann_qe"]["s_te"], float(res_rf_s.loc["S4_dann_qe", "auroc"]),
         float(res_rf_s.loc["S4_dann_qe", "ap"]), C_TEAL, "-"),
        ("A4d PatchCore Raw", anom["A4d_dinov2_retinal_patchcore"]["raw"][te],
         float(res_rf_a[(res_rf_a.run == "A4d_dinov2_retinal_patchcore") & (res_rf_a.score_type == "raw")]["auroc"].iloc[0]),
         float(res_rf_a[(res_rf_a.run == "A4d_dinov2_retinal_patchcore") & (res_rf_a.score_type == "raw")]["ap"].iloc[0]),
         C_ORANGE, "-."),
        ("A4d PatchCore Q-Adj (Sel. Anom)", anom["A4d_dinov2_retinal_patchcore"]["qadj"][te],
         float(res_rf_a[(res_rf_a.run == "A4d_dinov2_retinal_patchcore") & (res_rf_a.score_type == "quality_adjusted")]["auroc"].iloc[0]),
         float(res_rf_a[(res_rf_a.run == "A4d_dinov2_retinal_patchcore") & (res_rf_a.score_type == "quality_adjusted")]["ap"].iloc[0]),
         C_RED, "-."),
    ]
    for lbl, sc, auc, ap, col, ls in rf_curves:
        fpr, tpr, _ = roc_curve(y_rf, sc)
        axs[0].plot(fpr, tpr, color=col, ls=ls, lw=1.7, label=f"{lbl} ({auc:.3f})")
        prec, rec, _ = precision_recall_curve(y_rf, sc)
        axs[1].plot(rec, prec, color=col, ls=ls, lw=1.7, label=f"{lbl} ({ap:.3f})")

    axs[0].plot([0, 1], [0, 1], "k:", lw=1)
    axs[0].set_title("RFMiD Test ROC (n = 631, prev = 79.9%)")
    axs[0].set_xlabel("False Positive Rate")
    axs[0].set_ylabel("True Positive Rate")
    axs[0].legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.85)
    axs[0].grid(alpha=0.22)

    axs[1].axhline(y_rf.mean(), color="k", ls=":", lw=1, label=f"Base rate ({y_rf.mean():.3f})")
    axs[1].set_title("RFMiD Test Precision-Recall (n = 631)")
    axs[1].set_xlabel("Recall")
    axs[1].set_ylabel("Precision")
    axs[1].set_ylim(0.5, 1.02)
    axs[1].legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.85)
    axs[1].grid(alpha=0.22)

    fig.savefig(fig_dir / "fig2_roc_pr_curves.png", dpi=300)
    plt.close(fig)


def fig3_confusion_matrices(res_dir: Path, fig_dir: Path):
    cm_rf = pd.read_csv(res_dir / "selected_models_confusion_ppv_npv.csv")

    panels = [
        ("RFMiD Test: S0_frozen_qe",
         cm_rf[(cm_rf.task == "screening") & (cm_rf.model == "S0_frozen_qe") & (cm_rf.scope == "all_test")].iloc[0]),
        ("RFMiD Test: S4_dann_ft (Sel.)",
         cm_rf[(cm_rf.task == "screening") & (cm_rf.model == "S4_dann_ft") & (cm_rf.scope == "all_test")].iloc[0]),
        ("RFMiD Test: A4d Q-Adj (Sel.)",
         cm_rf[(cm_rf.task == "anomaly_quality_adjusted") & (cm_rf.scope == "all_test")].iloc[0]),
    ]

    fig, axs = plt.subplots(1, 3, figsize=(12.2, 4.3), dpi=300, constrained_layout=True)
    for ax, (title, r) in zip(axs.flat, panels):
        mat = np.array([[int(r["tn"]), int(r["fp"])], [int(r["fn"]), int(r["tp"])]], dtype=float)
        row_pct = mat / np.maximum(mat.sum(axis=1, keepdims=True), 1.0)
        ax.imshow(row_pct, cmap="Blues", vmin=0.0, vmax=1.0)
        labels = [["TN", "FP"], ["FN", "TP"]]
        for i in range(2):
            for j in range(2):
                val = int(mat[i, j])
                pct = 100.0 * row_pct[i, j]
                col = "white" if row_pct[i, j] > 0.55 else "#111111"
                ax.text(j, i, f"{labels[i][j]}\n{val}\n({pct:.1f}%)",
                        ha="center", va="center", color=col, fontsize=8.8, fontweight="bold")
        ax.set_xticks([0, 1], ["Pred Neg", "Pred Pos"])
        ax.set_yticks([0, 1], ["True Neg", "True Pos"])
        ax.set_title(
            f"{title}\nSens={r['sensitivity']:.3f}, Spec={r['specificity']:.3f}, "
            f"PPV={r['ppv']:.3f}, NPV={r['npv']:.3f}",
            fontsize=8.6
        )

    fig.suptitle("RFMiD Test Confusion Matrices at Locked Validation Thresholds (95% Target Sensitivity)",
                 fontsize=11.5, fontweight="bold")
    fig.savefig(fig_dir / "fig3_confusion_matrices.png", dpi=300)
    plt.close(fig)


def fig4_calibration(root: Path, fig_dir: Path):
    res_dir = root / "screening_anomaly/results"
    cal_rf = pd.read_csv(res_dir / "selected_screening_calibration.csv")
    bins_rf = pd.read_csv(res_dir / "selected_screening_calibration_bins.csv")

    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=300, constrained_layout=True)

    # Panel 1: RFMiD all_test
    for mdl, lbl, col in [("S0_frozen_qe", "S0_frozen_qe", C_BASE), ("S4_dann_ft", "S4_dann_ft", C_BLUE)]:
        sub = bins_rf[(bins_rf.task == "screening") & (bins_rf.model == mdl) & (bins_rf.scope == "all_test")].dropna()
        cr = cal_rf[(cal_rf.task == "screening") & (cal_rf.model == mdl) & (cal_rf.scope == "all_test")].iloc[0]
        axs[0].plot(sub["mean_pred"], sub["frac_pos"], "o-", color=col, lw=1.6,
                    label=f"{lbl}\n(Brier={cr['brier']:.3f}, ECE={cr['ece_10bin']:.3f}, slope={cr['cal_slope']:.2f})")
    axs[0].plot([0, 1], [0, 1], "k:", lw=1)
    axs[0].set_title("RFMiD Test Calibration (prev = 79.9%)")
    axs[0].set_xlabel("Mean predicted probability")
    axs[0].set_ylabel("Observed Disease_Risk fraction")
    axs[0].legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.88, fontsize=7.5)
    axs[0].grid(alpha=0.22)

    # Panel 2: RFMiD LOCO S4_dann_qe
    for held, col in zip(["2048x1536", "2144x1424", "4288x2848"], [C_ORANGE, C_TEAL, C_BLUE]):
        sub = bins_rf[(bins_rf.task == "loco_screening") & (bins_rf.model == "S4_dann_qe") & (bins_rf.scope == f"held_{held}")].dropna()
        cr = cal_rf[(cal_rf.task == "loco_screening") & (cal_rf.model == "S4_dann_qe") & (cal_rf.scope == f"held_{held}")].iloc[0]
        axs[1].plot(sub["mean_pred"], sub["frac_pos"], "o-", color=col, lw=1.5,
                    label=f"Held {held} (Brier={cr['brier']:.3f}, ECE={cr['ece_10bin']:.3f})")
    axs[1].plot([0, 1], [0, 1], "k:", lw=1)
    axs[1].set_title("RFMiD LOCO Calibration: S4_dann_qe")
    axs[1].set_xlabel("Mean predicted probability")
    axs[1].set_ylabel("Observed Disease_Risk fraction")
    axs[1].legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.88, fontsize=7.5)
    axs[1].grid(alpha=0.22)

    fig.savefig(fig_dir / "fig4_calibration.png", dpi=300)
    plt.close(fig)


def fig5_per_camera_and_loco(res_dir: Path, fig_dir: Path):
    scr_pc = pd.read_csv(res_dir / "screening_step3_test_per_camera.csv")
    loco_c = pd.read_csv(res_dir / "screening_step3_loco_test.csv")
    loco_m = pd.read_csv(res_dir / "screening_step3_loco_mean.csv")
    scr = pd.read_csv(res_dir / "screening_step3_test.csv")
    cams = ["2048x1536", "2144x1424", "4288x2848"]

    fig, axs = plt.subplots(1, 3, figsize=(15.0, 4.7), dpi=300, constrained_layout=True)

    # Panel A: Step 3 Screening + LOCO Progression (all runs, including S1)
    order = [
        "S0_frozen_qe", "S1_harmonized_qe",
        "S2_partial_ft", "S2_partial_qe",
        "S3_camera_aug_ft", "S3_camera_aug_qe",
        "S4_dann_ft", "S4_dann_qe",
    ]
    labels = [
        "S0 Frozen + Q", "S1 Harmonized + Q",
        "S2 Partial FT", "S2 Partial FT + Q",
        "S3 CamAug FT", "S3 CamAug FT + Q",
        "S4 DANN FT *", "S4 DANN + Q *LOCO",
    ]
    s_df = scr.set_index("run").loc[order]
    lm_df = loco_m.set_index("run").loc[order]
    yp = np.arange(len(order))
    axs[0].errorbar(s_df["auroc"], yp, xerr=[s_df["auroc"] - s_df["auroc_lo"], s_df["auroc_hi"] - s_df["auroc"]],
                    fmt="o", color=C_BLUE, label="Standard Test AUROC", capsize=3)
    axs[0].plot(lm_df["mean_test_auroc"], yp, "D-", color=C_TEAL, label="Mean LOCO Test AUROC")
    axs[0].set_yticks(yp, labels)
    axs[0].set_xlabel("RFMiD Test AUROC")
    axs[0].set_title("Step 3 Screening & LOCO Ablations")
    axs[0].legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.88)
    axs[0].grid(axis="x", alpha=0.22)

    # Panel B: Per-camera standard screening test AUROC
    x = np.arange(len(cams))
    w = 0.26
    for idx, (rid, lbl, col) in enumerate([
        ("S0_frozen_qe", "S0_frozen_qe", C_BASE),
        ("S1_harmonized_qe", "S1_harmonized_qe", C_ORANGE),
        ("S4_dann_ft", "S4_dann_ft (Sel.)", C_BLUE),
    ]):
        sub = scr_pc[scr_pc.run == rid].set_index("camera").loc[cams]
        axs[1].bar(x + (idx - 1) * w, sub["auroc"], w,
                   yerr=[sub["auroc"] - sub["auroc_lo"], sub["auroc_hi"] - sub["auroc"]],
                   capsize=3, color=col, label=lbl)
    axs[1].set_xticks(x, cams)
    axs[1].set_ylim(0.55, 1.03)
    axs[1].set_ylabel("Test AUROC (95% CI)")
    axs[1].set_title("Standard Test AUROC by Camera")
    axs[1].legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.88)
    axs[1].grid(axis="y", alpha=0.22)

    # Panel C: Per-camera LOCO held-out AUROC
    for idx, (rid, lbl, col) in enumerate([
        ("S0_frozen_qe", "S0_frozen_qe", C_BASE),
        ("S3_camera_aug_ft", "S3_camera_aug_ft", C_BLUE),
        ("S4_dann_qe", "S4_dann_qe (LOCO Sel.)", C_TEAL),
    ]):
        sub = loco_c[loco_c.run == rid].set_index("held_out_camera").loc[cams]
        axs[2].bar(x + (idx - 1) * w, sub["auroc"], w,
                   yerr=[sub["auroc"] - sub["auroc_lo"], sub["auroc_hi"] - sub["auroc"]],
                   capsize=3, color=col, label=lbl)
    axs[2].set_xticks(x, cams)
    axs[2].set_ylim(0.55, 1.03)
    axs[2].set_ylabel("Held-Out Camera AUROC (95% CI)")
    axs[2].set_title("LOCO Generalization by Held Camera")
    axs[2].legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.88)
    axs[2].grid(axis="y", alpha=0.22)

    fig.savefig(fig_dir / "fig5_per_camera_and_loco.png", dpi=300)
    plt.close(fig)


def fig_supp_external_messidor2(root: Path, val_dir: Path, cache_dir: Path, fig_dir: Path):
    res_dir = root / "screening_anomaly/results"
    ms, valid, y_m2_ref, _ = _load_messidor2_eval(val_dir, cache_dir)
    rf_s = pd.read_csv(res_dir / "screening_step3_test.csv").set_index("run")
    rf_a = pd.read_csv(res_dir / "anomaly_step3_test.csv")
    m2 = pd.read_csv(res_dir / "external_messidor2_results.csv")
    m2_ref = m2[m2.target == "primary_referable_DR_ge_2"].set_index("model")
    m2_any = m2[m2.target == "secondary_any_DR_ge_1"].set_index("model")

    fig = plt.figure(figsize=(14.4, 12.6), dpi=300, constrained_layout=True)
    gs = fig.add_gridspec(3, 6, height_ratios=[1.0, 1.0, 0.92])

    # Row 0: Messidor-2 ROC and PR curves (Referable DR >= 2)
    ax_roc = fig.add_subplot(gs[0, 0:3])
    ax_pr = fig.add_subplot(gs[0, 3:6])
    m2_curves = [
        ("S0_frozen_qe", "S0_frozen_qe", ms["probs_s0"][valid], C_BASE, "--"),
        ("S4_dann_ft", "S4_dann_ft", ms["probs_s4_ft"][valid], C_BLUE, "-"),
        ("S4_dann_qe_all3cams", "S4_dann_qe_all3cams", ms["probs_s4_qe"][valid], C_TEAL, "-"),
        ("A4d PatchCore Raw", "A4d_dinov2_retinal_patchcore_raw", ms["a4d_raw"][valid], C_ORANGE, "-."),
        ("A4d PatchCore Q-Adj", "A4d_dinov2_retinal_patchcore_qadj", ms["a4d_qadj"][valid], C_RED, "-."),
    ]
    for lbl, key, sc, col, ls in m2_curves:
        auc = float(m2_ref.loc[key, "auroc"])
        ap = float(m2_ref.loc[key, "ap"])
        fpr, tpr, _ = roc_curve(y_m2_ref, sc)
        ax_roc.plot(fpr, tpr, color=col, ls=ls, lw=1.7, label=f"{lbl} ({auc:.3f})")
        prec, rec, _ = precision_recall_curve(y_m2_ref, sc)
        ax_pr.plot(rec, prec, color=col, ls=ls, lw=1.7, label=f"{lbl} ({ap:.3f})")

    ax_roc.plot([0, 1], [0, 1], "k:", lw=1)
    ax_roc.set_title("A. Messidor-2 ROC: Referable DR >= 2 (n = 1,744 / 874 pts)")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.88)
    ax_roc.grid(alpha=0.22)

    ax_pr.axhline(y_m2_ref.mean(), color="k", ls=":", lw=1, label=f"Base rate ({y_m2_ref.mean():.3f})")
    ax_pr.set_title("B. Messidor-2 Precision-Recall: Referable DR >= 2 (prev = 26.2%)")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_ylim(0.0, 1.02)
    ax_pr.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.88)
    ax_pr.grid(alpha=0.22)

    # Row 1 Left: Internal (RFMiD) vs External (Messidor-2) AUROC with 95% CIs
    ax_cmp = fig.add_subplot(gs[1, 0:3])
    models_list = [
        ("S0_frozen_qe", "S0_frozen_qe", "S0_frozen_qe", "scr"),
        ("S4_dann_ft", "S4_dann_ft", "S4_dann_ft", "scr"),
        ("S4_dann_qe\n(all-3-cam)", "S4_dann_qe", "S4_dann_qe_all3cams", "scr"),
        ("A4d PatchCore\n(Raw)", "raw", "A4d_dinov2_retinal_patchcore_raw", "anom"),
        ("A4d PatchCore\n(Q-Adj)", "quality_adjusted", "A4d_dinov2_retinal_patchcore_qadj", "anom"),
    ]
    x = np.arange(len(models_list))
    w = 0.26
    for b_idx, (cohort_lbl, col, getter) in enumerate([
        ("RFMiD Test (Any Disease, image CI)", C_BLUE,
         lambda k, kind: rf_s.loc[k] if kind == "scr" else rf_a[(rf_a.run == "A4d_dinov2_retinal_patchcore") & (rf_a.score_type == k)].iloc[0]),
        ("Messidor-2 (Referable DR >= 2, patient CI)", C_ORANGE,
         lambda k, kind: m2_ref.loc[k]),
        ("Messidor-2 (Any DR >= 1, patient CI)", C_RED,
         lambda k, kind: m2_any.loc[k]),
    ]):
        vals, lo_e, hi_e = [], [], []
        for _, rf_k, m2_k, kind in models_list:
            row = getter(rf_k if b_idx == 0 else m2_k, kind)
            v = float(row["auroc"])
            vals.append(v)
            lo_e.append(v - float(row["auroc_lo"]))
            hi_e.append(float(row["auroc_hi"]) - v)
        ax_cmp.bar(x + (b_idx - 1) * w, vals, w, yerr=[lo_e, hi_e], capsize=3, color=col, label=cohort_lbl, alpha=0.92)
    ax_cmp.axhline(0.5, color="k", ls=":", lw=1)
    ax_cmp.set_xticks(x, [m[0] for m in models_list])
    ax_cmp.set_ylim(0.45, 1.04)
    ax_cmp.set_ylabel("AUROC (95% Bootstrap CI)")
    ax_cmp.set_title("C. Internal (RFMiD) vs. External (Messidor-2) AUROC")
    ax_cmp.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9, fontsize=7.5)
    ax_cmp.grid(axis="y", alpha=0.22)

    # Row 1 Right: Messidor-2 calibration (Referable DR >= 2)
    ax_cal = fig.add_subplot(gs[1, 3:6])
    edges = np.linspace(0.0, 1.0, 11)
    for key, lbl, col in [
        ("S0_frozen_qe", "S0_frozen_qe", C_BASE),
        ("S4_dann_ft", "S4_dann_ft", C_BLUE),
        ("S4_dann_qe_all3cams", "S4_dann_qe_all3cams", C_TEAL),
    ]:
        p_arr = ms[{"S0_frozen_qe": "probs_s0", "S4_dann_ft": "probs_s4_ft", "S4_dann_qe_all3cams": "probs_s4_qe"}[key]][valid]
        xs, ys = [], []
        for i in range(10):
            m = (p_arr >= edges[i]) & (p_arr < edges[i + 1]) if i < 9 else (p_arr >= edges[i]) & (p_arr <= edges[i + 1])
            if m.sum() >= 5:
                xs.append(float(p_arr[m].mean()))
                ys.append(float(y_m2_ref[m].mean()))
        cr = m2_ref.loc[key]
        ax_cal.plot(xs, ys, "o-", color=col, lw=1.6,
                    label=f"{lbl} (Brier={cr['brier']:.3f}, ECE={cr['ece_10bin']:.3f}, slope={cr['cal_slope']:.2f})")
    ax_cal.plot([0, 1], [0, 1], "k:", lw=1)
    ax_cal.set_title("D. Messidor-2 External Calibration (DR >= 2, prev = 26.2%)")
    ax_cal.set_xlabel("Mean predicted probability")
    ax_cal.set_ylabel("Observed Referable DR fraction")
    ax_cal.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.88, fontsize=7.5)
    ax_cal.grid(alpha=0.22)

    # Row 2: Messidor-2 Confusion matrices at locked RFMiD thresholds
    cm_panels = [
        ("E. S0_frozen_qe (DR >= 2)", m2_ref.loc["S0_frozen_qe"]),
        ("F. S4_dann_ft (DR >= 2)", m2_ref.loc["S4_dann_ft"]),
        ("G. A4d Q-Adj (DR >= 2)", m2_ref.loc["A4d_dinov2_retinal_patchcore_qadj"]),
    ]
    for idx, (title, r) in enumerate(cm_panels):
        ax_cm = fig.add_subplot(gs[2, 2 * idx: 2 * idx + 2])
        mat = np.array([[int(r["tn"]), int(r["fp"])], [int(r["fn"]), int(r["tp"])]], dtype=float)
        row_pct = mat / np.maximum(mat.sum(axis=1, keepdims=True), 1.0)
        ax_cm.imshow(row_pct, cmap="Blues", vmin=0.0, vmax=1.0)
        labels = [["TN", "FP"], ["FN", "TP"]]
        for i in range(2):
            for j in range(2):
                val = int(mat[i, j])
                pct = 100.0 * row_pct[i, j]
                col = "white" if row_pct[i, j] > 0.55 else "#111111"
                ax_cm.text(j, i, f"{labels[i][j]}\n{val}\n({pct:.1f}%)",
                           ha="center", va="center", color=col, fontsize=8.8, fontweight="bold")
        ax_cm.set_xticks([0, 1], ["Pred Neg", "Pred Pos"])
        ax_cm.set_yticks([0, 1], ["True Neg", "True Pos"])
        ax_cm.set_title(
            f"{title}\nSens={r['sensitivity']:.3f}, Spec={r['specificity']:.3f}, "
            f"PPV={r['ppv']:.3f}, NPV={r['npv']:.3f}",
            fontsize=8.6,
        )

    fig.suptitle("Supplementary External Validation on Messidor-2 (Frozen RFMiD Models & Thresholds, n = 1,744 / 874 Patients)",
                 fontsize=12.5, fontweight="bold")
    fig.savefig(fig_dir / "fig_supp_external_messidor2.png", dpi=300)
    plt.close(fig)


def fig7_anomaly_comparison(res_dir: Path, fig_dir: Path):
    base = pd.read_csv(res_dir / "baseline_e0_e5_anomaly.csv")
    step3 = pd.read_csv(res_dir / "anomaly_step3_test.csv")

    fig, axs = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=300, constrained_layout=True)

    exps = ["E0", "E1", "E2", "E3", "E4", "E5"]
    x = np.arange(len(exps))
    w = 0.2
    rb = base[base.score_type == "raw"].set_index("experiment").loc[exps]
    qb = base[base.score_type == "quality_adjusted"].set_index("experiment").loc[exps]
    axs[0].bar(x - 1.5 * w, rb["old_test_auroc"], w, label="Old Raw (all-train)", color="#9aa5b1")
    axs[0].bar(x - 0.5 * w, rb["auroc"], w, label="Corrected Raw (normal-only)", color=C_BLUE)
    axs[0].bar(x + 0.5 * w, qb["old_test_auroc"], w, label="Old Q-Adj (all-train)", color="#dfc19a")
    axs[0].bar(x + 1.5 * w, qb["auroc"], w, label="Corrected Q-Adj (normal-only)", color=C_ORANGE)
    axs[0].set_xticks(x, exps)
    axs[0].set_ylim(0.55, 0.95)
    axs[0].set_ylabel("RFMiD Test AUROC")
    axs[0].set_title("Anomaly Baselines: All-Train vs. Normal-Only Fitting")
    axs[0].legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.88, fontsize=7.5)
    axs[0].grid(axis="y", alpha=0.22)

    order = [
        "A1a_mobilenet_knn_global",
        "A1b_mobilenet_knn_camnorm",
        "A2_mobilenet_mahalanobis",
        "A3_mobilenet_patchcore",
        "A4a_dinov2_retinal_knn_global",
        "A4b_dinov2_retinal_knn_camnorm",
        "A4c_dinov2_retinal_mahalanobis",
        "A4d_dinov2_retinal_patchcore",
        "A5_dinov2_global_plus_patchcore",
        "A6a_flair_knn_overlap_ref",
        "A6b_flair_mahalanobis_overlap_ref",
    ]
    labels = [
        "MNv2 kNN (global)", "MNv2 kNN (camera)", "MNv2 Mahalanobis", "MNv2 PatchCore",
        "Retinal DINOv2 kNN (global)", "Retinal DINOv2 kNN (camera)",
        "Retinal DINOv2 Mahalanobis", "Retinal DINOv2 PatchCore *Sel",
        "Retinal DINOv2 Global+Patch",
        "FLAIR kNN (RFMiD overlap)", "FLAIR Mahal (RFMiD overlap)",
    ]
    yp = np.arange(len(order))
    rdf = step3[step3.score_type == "raw"].set_index("run").loc[order]
    qdf = step3[step3.score_type == "quality_adjusted"].set_index("run").loc[order]

    axs[1].errorbar(rdf["auroc"], yp + 0.14,
                    xerr=[rdf["auroc"] - rdf["auroc_lo"], rdf["auroc_hi"] - rdf["auroc"]],
                    fmt="o", color=C_BLUE, label="Raw anomaly", capsize=3)
    axs[1].errorbar(qdf["auroc"], yp - 0.14,
                    xerr=[qdf["auroc"] - qdf["auroc_lo"], qdf["auroc_hi"] - qdf["auroc"]],
                    fmt="s", color=C_ORANGE, label="Quality-adjusted anomaly", capsize=3)
    axs[1].axvline(float(qb.loc["E5", "auroc"]), ls="--", color=C_ORANGE, alpha=0.6, label="E5 Q-Adj baseline (0.851)")
    axs[1].axhline(8.5, ls=":", color=C_RED, alpha=0.7)
    axs[1].set_yticks(yp, labels)
    axs[1].set_ylim(-0.7, len(order) - 0.3)
    axs[1].set_xlabel("RFMiD Test AUROC (95% CI)")
    axs[1].set_title("Step 3 Anomaly Detectors (Including Overlap Reference)")
    axs[1].legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.9, fontsize=7.5)
    axs[1].grid(axis="x", alpha=0.22)

    fig.savefig(fig_dir / "fig7_anomaly_comparison.png", dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--val_dir", default="Validation Data")
    ap.add_argument("--figures", default="screening_anomaly/figures")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    val_dir = Path(args.val_dir).resolve()
    fig_dir = Path(args.figures).resolve()
    fig_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(__file__).resolve().parent / ".cache"
    res_dir = root / "screening_anomaly/results"

    # Remove superseded figures so figures/ contains only the final RFMiD + supplementary external figure set
    for old in [
        "fig_anomaly_baselines_and_ablation.png",
        "fig_per_camera_selected.png",
        "fig_screening_and_loco.png",
        "fig_selected_calibration.png",
        "fig6_internal_vs_external_auroc.png",
    ]:
        p = fig_dir / old
        if p.exists():
            p.unlink()

    fig1_pipeline_diagram(fig_dir)
    fig2_roc_pr_curves(root, cache_dir, fig_dir)
    fig3_confusion_matrices(res_dir, fig_dir)
    fig4_calibration(root, fig_dir)
    fig5_per_camera_and_loco(res_dir, fig_dir)
    fig7_anomaly_comparison(res_dir, fig_dir)
    fig_supp_external_messidor2(root, val_dir, cache_dir, fig_dir)
    print("Generated final 300-DPI figures (6 RFMiD main + 1 supplementary Messidor-2) in", fig_dir)


if __name__ == "__main__":
    main()
