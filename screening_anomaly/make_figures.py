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


def _load_odir_eval(res_dir: Path, cache_dir: Path):
    od = np.load(cache_dir / "odir_locked_scores.npz", allow_pickle=True)
    lab = pd.read_csv(res_dir / "odir_eye_labels.csv")
    lab["fl"] = lab["filename"].astype(str).str.strip().str.lower()
    fnames = [str(x).lower() for x in od["filenames"]]
    m = pd.DataFrame({"fl": fnames}).merge(lab.drop_duplicates("fl"), on="fl", how="left")
    valid = m["abnormal"].notna().values
    y_abn = m.loc[valid, "abnormal"].values.astype(int)
    dr_mask = valid & ((m["dr_eye"].fillna(0).values == 1) | (m["abnormal"].fillna(1).values == 0))
    y_dr = m.loc[dr_mask, "dr_eye"].values.astype(int)
    return od, valid, y_abn, dr_mask, y_dr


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


def fig_supp_external_validation(root: Path, val_dir: Path, cache_dir: Path, fig_dir: Path):
    res_dir = root / "screening_anomaly/results"
    ms, valid_m2, y_m2_ref, _ = _load_messidor2_eval(val_dir, cache_dir)
    od, valid_od, y_od_abn, _, _ = _load_odir_eval(res_dir, cache_dir)
    rf_s = pd.read_csv(res_dir / "screening_step3_test.csv").set_index("run")
    rf_a = pd.read_csv(res_dir / "anomaly_step3_test.csv")
    m2 = pd.read_csv(res_dir / "external_messidor2_results.csv")
    m2_ref = m2[m2.target == "primary_referable_DR_ge_2"].set_index("model")
    m2_any = m2[m2.target == "secondary_any_DR_ge_1"].set_index("model")
    od_r = pd.read_csv(res_dir / "external_odir_results.csv")
    od_abn = od_r[od_r.target == "primary_any_abnormal"].set_index("model")
    od_dr = od_r[od_r.target == "secondary_DR_vs_normal"].set_index("model")

    fig = plt.figure(figsize=(14.4, 18.8), dpi=300, constrained_layout=True)
    gs = fig.add_gridspec(5, 6, height_ratios=[1.05, 0.95, 0.95, 0.78, 0.78])

    # Row 0 Left: Internal (RFMiD) vs External (Messidor-2 & ODIR-5K) AUROC with 95% CIs
    ax_cmp = fig.add_subplot(gs[0, 0:3])
    models_list = [
        ("S0_frozen_qe", "S0_frozen_qe", "S0_frozen_qe", "scr"),
        ("S4_dann_ft", "S4_dann_ft", "S4_dann_ft", "scr"),
        ("S4_dann_qe\n(all-3-cam)", "S4_dann_qe", "S4_dann_qe_all3cams", "scr"),
        ("A4d PatchCore\n(Raw)", "raw", "A4d_dinov2_retinal_patchcore_raw", "anom"),
        ("A4d PatchCore\n(Q-Adj)", "quality_adjusted", "A4d_dinov2_retinal_patchcore_qadj", "anom"),
    ]
    x = np.arange(len(models_list))
    w = 0.155
    cohorts = [
        ("RFMiD Test (Any Disease, n=631)", C_BLUE,
         lambda k, kind: rf_s.loc[k] if kind == "scr" else rf_a[(rf_a.run == "A4d_dinov2_retinal_patchcore") & (rf_a.score_type == k)].iloc[0]),
        ("Messidor-2 (Referable DR >= 2, n=1,744)", C_ORANGE,
         lambda k, kind: m2_ref.loc[k]),
        ("Messidor-2 (Any DR >= 1, n=1,744)", C_RED,
         lambda k, kind: m2_any.loc[k]),
        ("ODIR-5K (Any Abnormal, n=6,970)", C_TEAL,
         lambda k, kind: od_abn.loc[k]),
        ("ODIR-5K (DR vs Normal, n=4,896)", C_PURPLE,
         lambda k, kind: od_dr.loc[k]),
    ]
    for b_idx, (cohort_lbl, col, getter) in enumerate(cohorts):
        vals, lo_e, hi_e = [], [], []
        for _, rf_k, ext_k, kind in models_list:
            row = getter(rf_k if b_idx == 0 else ext_k, kind)
            v = float(row["auroc"])
            vals.append(v)
            lo_e.append(v - float(row["auroc_lo"]))
            hi_e.append(float(row["auroc_hi"]) - v)
        ax_cmp.bar(x + (b_idx - 2.0) * w, vals, w, yerr=[lo_e, hi_e], capsize=2, color=col, label=cohort_lbl, alpha=0.92)
    ax_cmp.axhline(0.5, color="k", ls=":", lw=1)
    ax_cmp.set_xticks(x, [m[0] for m in models_list])
    ax_cmp.set_ylim(0.45, 1.06)
    ax_cmp.set_ylabel("AUROC (95% Bootstrap CI)")
    ax_cmp.set_title("A. Internal (RFMiD) vs. External (Messidor-2 & ODIR-5K) AUROC")
    ax_cmp.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9, fontsize=7.2)
    ax_cmp.grid(axis="y", alpha=0.22)

    # Row 0 Right: External Calibration (Messidor-2 DR>=2 & ODIR-5K Any Abnormal)
    ax_cal = fig.add_subplot(gs[0, 3:6])
    edges = np.linspace(0.0, 1.0, 11)
    for ds_lbl, arr_src, valid_m, y_arr, res_idx, ls in [
        ("M2", ms, valid_m2, y_m2_ref, m2_ref, "-"),
        ("ODIR", od, valid_od, y_od_abn, od_abn, "--"),
    ]:
        for key, lbl, col in [
            ("S0_frozen_qe", "S0", C_BASE),
            ("S4_dann_ft", "S4_ft", C_BLUE),
            ("S4_dann_qe_all3cams", "S4_qe", C_TEAL),
        ]:
            p_arr = arr_src[{"S0_frozen_qe": "probs_s0", "S4_dann_ft": "probs_s4_ft", "S4_dann_qe_all3cams": "probs_s4_qe"}[key]][valid_m]
            xs, ys = [], []
            for i in range(10):
                m = (p_arr >= edges[i]) & (p_arr < edges[i + 1]) if i < 9 else (p_arr >= edges[i]) & (p_arr <= edges[i + 1])
                if m.sum() >= 5:
                    xs.append(float(p_arr[m].mean()))
                    ys.append(float(y_arr[m].mean()))
            cr = res_idx.loc[key]
            ax_cal.plot(xs, ys, "o" + ls, color=col, lw=1.5, markersize=4.5,
                        label=f"{ds_lbl} {lbl} (ECE={cr['ece_10bin']:.3f}, slope={cr['cal_slope']:.2f})")
    ax_cal.plot([0, 1], [0, 1], "k:", lw=1)
    ax_cal.set_title("B. External Calibration (Messidor-2 DR >= 2 & ODIR Any Abnormal)")
    ax_cal.set_xlabel("Mean predicted probability")
    ax_cal.set_ylabel("Observed positive fraction")
    ax_cal.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.9, fontsize=7.0, ncol=2)
    ax_cal.grid(alpha=0.22)

    # Row 1 & Row 2: ROC & PR curves side by side (Messidor-2 left, ODIR-5K right)
    ax_m2_roc = fig.add_subplot(gs[1, 0:3])
    ax_od_roc = fig.add_subplot(gs[1, 3:6])
    ax_m2_pr = fig.add_subplot(gs[2, 0:3])
    ax_od_pr = fig.add_subplot(gs[2, 3:6])

    curve_specs = [
        ("S0_frozen_qe", "S0_frozen_qe", "probs_s0", C_BASE, "--"),
        ("S4_dann_ft", "S4_dann_ft", "probs_s4_ft", C_BLUE, "-"),
        ("S4_dann_qe_all3cams", "S4_dann_qe_all3cams", "probs_s4_qe", C_TEAL, "-"),
        ("A4d PatchCore Raw", "A4d_dinov2_retinal_patchcore_raw", "a4d_raw", C_ORANGE, "-."),
        ("A4d PatchCore Q-Adj", "A4d_dinov2_retinal_patchcore_qadj", "a4d_qadj", C_RED, "-."),
    ]
    for lbl, key, arr_k, col, ls in curve_specs:
        # Messidor-2
        sc_m = ms[arr_k][valid_m2]
        fpr, tpr, _ = roc_curve(y_m2_ref, sc_m)
        ax_m2_roc.plot(fpr, tpr, color=col, ls=ls, lw=1.7, label=f"{lbl} ({float(m2_ref.loc[key, 'auroc']):.3f})")
        prec, rec, _ = precision_recall_curve(y_m2_ref, sc_m)
        ax_m2_pr.plot(rec, prec, color=col, ls=ls, lw=1.7, label=f"{lbl} ({float(m2_ref.loc[key, 'ap']):.3f})")
        # ODIR-5K
        sc_o = od[arr_k][valid_od]
        fpr, tpr, _ = roc_curve(y_od_abn, sc_o)
        ax_od_roc.plot(fpr, tpr, color=col, ls=ls, lw=1.7, label=f"{lbl} ({float(od_abn.loc[key, 'auroc']):.3f})")
        prec, rec, _ = precision_recall_curve(y_od_abn, sc_o)
        ax_od_pr.plot(rec, prec, color=col, ls=ls, lw=1.7, label=f"{lbl} ({float(od_abn.loc[key, 'ap']):.3f})")

    for ax_r, title_r in [
        (ax_m2_roc, "C. Messidor-2 ROC: Referable DR >= 2 (n = 1,744 / 874 pts)"),
        (ax_od_roc, "D. ODIR-5K ROC: Any Abnormal (n = 6,970 / 3,499 pts)"),
    ]:
        ax_r.plot([0, 1], [0, 1], "k:", lw=1)
        ax_r.set_title(title_r)
        ax_r.set_xlabel("False Positive Rate")
        ax_r.set_ylabel("True Positive Rate")
        ax_r.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.88)
        ax_r.grid(alpha=0.22)

    for ax_p, y_base, title_p in [
        (ax_m2_pr, y_m2_ref.mean(), "E. Messidor-2 PR: Referable DR >= 2 (prev = 26.2%)"),
        (ax_od_pr, y_od_abn.mean(), "F. ODIR-5K PR: Any Abnormal (prev = 55.6%)"),
    ]:
        ax_p.axhline(y_base, color="k", ls=":", lw=1, label=f"Base rate ({y_base:.3f})")
        ax_p.set_title(title_p)
        ax_p.set_xlabel("Recall")
        ax_p.set_ylabel("Precision")
        ax_p.set_ylim(0.0, 1.02)
        ax_p.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.88)
        ax_p.grid(alpha=0.22)

    # Row 3 (Messidor-2) & Row 4 (ODIR-5K): Confusion matrices at locked RFMiD thresholds
    cm_specs = [
        (3, [
            ("G. Messidor-2 (DR>=2): S0_frozen_qe", m2_ref.loc["S0_frozen_qe"]),
            ("H. Messidor-2 (DR>=2): S4_dann_ft", m2_ref.loc["S4_dann_ft"]),
            ("I. Messidor-2 (DR>=2): A4d Q-Adj", m2_ref.loc["A4d_dinov2_retinal_patchcore_qadj"]),
        ]),
        (4, [
            ("J. ODIR-5K (Abnormal): S0_frozen_qe", od_abn.loc["S0_frozen_qe"]),
            ("K. ODIR-5K (Abnormal): S4_dann_ft", od_abn.loc["S4_dann_ft"]),
            ("L. ODIR-5K (Abnormal): A4d Q-Adj", od_abn.loc["A4d_dinov2_retinal_patchcore_qadj"]),
        ]),
    ]
    for row_i, panels in cm_specs:
        for idx, (title, r) in enumerate(panels):
            ax_cm = fig.add_subplot(gs[row_i, 2 * idx: 2 * idx + 2])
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
                               ha="center", va="center", color=col, fontsize=8.6, fontweight="bold")
            ax_cm.set_xticks([0, 1], ["Pred Neg", "Pred Pos"])
            ax_cm.set_yticks([0, 1], ["True Neg", "True Pos"])
            ax_cm.set_title(
                f"{title}\nSens={r['sensitivity']:.3f}, Spec={r['specificity']:.3f}, "
                f"PPV={r['ppv']:.3f}, NPV={r['npv']:.3f}",
                fontsize=8.5,
            )

    fig.suptitle("Supplementary External Validation: Messidor-2 (n = 1,744 / 874 pts) & ODIR-5K (n = 6,970 / 3,499 pts) with Frozen RFMiD Models",
                 fontsize=12.2, fontweight="bold")
    fig.savefig(fig_dir / "fig_supp_external_validation.png", dpi=300)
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
        "fig1_pipeline_diagram.png",
        "fig_supp_external_messidor2.png",
    ]:
        p = fig_dir / old
        if p.exists():
            p.unlink()

    fig2_roc_pr_curves(root, cache_dir, fig_dir)
    fig3_confusion_matrices(res_dir, fig_dir)
    fig4_calibration(root, fig_dir)
    fig5_per_camera_and_loco(res_dir, fig_dir)
    fig7_anomaly_comparison(res_dir, fig_dir)
    fig_supp_external_validation(root, val_dir, cache_dir, fig_dir)
    print("Generated final 300-DPI figures (5 RFMiD main + 1 supplementary external) in", fig_dir)


if __name__ == "__main__":
    main()
