"""Post-selection diagnostics (paired AUROC diff CIs, PPV/NPV, confusion matrices, calibration).

Reads locked predictions from .cache/screening_step3_preds.pt and .cache/anomaly_step3_preds.pt
without retraining or changing any model selection.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import SEED, load_metadata_and_labels, load_variant_arrays


def confusion_ppv_npv_ci(y: np.ndarray, score: np.ndarray, threshold: float, n_boot: int = 1000, seed: int = SEED):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=np.float64)
    pred = score >= threshold
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    tn = int((~pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    ppv = float(tp / max(tp + fp, 1))
    npv = float(tn / max(tn + fn, 1))
    sens = float(tp / max(tp + fn, 1))
    spec = float(tn / max(tn + fp, 1))

    rng = np.random.default_rng(seed)
    pos_idx, neg_idx = np.where(y == 1)[0], np.where(y == 0)[0]
    b_ppv, b_npv = [], []
    for _ in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        yb, pb = y[idx], score[idx] >= threshold
        tpb = int((pb & (yb == 1)).sum())
        fpb = int((pb & (yb == 0)).sum())
        tnb = int((~pb & (yb == 0)).sum())
        fnb = int((~pb & (yb == 1)).sum())
        b_ppv.append(tpb / max(tpb + fpb, 1))
        b_npv.append(tnb / max(tnb + fnb, 1))

    return {
        "n": int(len(y)),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "sensitivity": sens, "specificity": spec,
        "ppv": ppv, "ppv_lo": float(np.percentile(b_ppv, 2.5)), "ppv_hi": float(np.percentile(b_ppv, 97.5)),
        "npv": npv, "npv_lo": float(np.percentile(b_npv, 2.5)), "npv_hi": float(np.percentile(b_npv, 97.5)),
    }


def calibration_metrics(y: np.ndarray, prob: np.ndarray, n_bins: int = 10):
    y = np.asarray(y, dtype=int)
    prob = np.clip(np.asarray(prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    brier = float(brier_score_loss(y, prob))
    logit = np.log(prob / (1.0 - prob)).reshape(-1, 1)
    # Unregularized logistic recalibration (Platt scaling diagnostics)
    lr_cal = LogisticRegression(C=1e6, max_iter=1000).fit(logit, y)
    slope = float(lr_cal.coef_[0, 0])
    intercept = float(lr_cal.intercept_[0])

    # Uniform-bin ECE + reliability curve bins
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_rows = []
    n = len(y)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (prob >= lo) & (prob < hi) if i < n_bins - 1 else (prob >= lo) & (prob <= hi)
        cnt = int(m.sum())
        if cnt > 0:
            mp = float(prob[m].mean())
            fp = float(y[m].mean())
            ece += (cnt / n) * abs(fp - mp)
        else:
            mp, fp = np.nan, np.nan
        bin_rows.append({"bin_lo": float(lo), "bin_hi": float(hi), "count": cnt, "mean_pred": mp, "frac_pos": fp})

    return {"brier": brier, "ece_10bin": float(ece), "cal_intercept": intercept, "cal_slope": slope}, bin_rows


def paired_auroc_diff_ci(y: np.ndarray, s_new: np.ndarray, s_base: np.ndarray, n_boot: int = 2000, seed: int = SEED):
    y = np.asarray(y, dtype=int)
    s_new = np.asarray(s_new, dtype=np.float64)
    s_base = np.asarray(s_base, dtype=np.float64)
    auc_new = float(roc_auc_score(y, s_new))
    auc_base = float(roc_auc_score(y, s_base))
    diff_obs = auc_new - auc_base

    rng = np.random.default_rng(seed)
    pos_idx, neg_idx = np.where(y == 1)[0], np.where(y == 0)[0]
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        diffs[b] = roc_auc_score(y[idx], s_new[idx]) - roc_auc_score(y[idx], s_base[idx])

    p_two = float(2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return {
        "n": int(len(y)),
        "auroc_new": auc_new,
        "auroc_base": auc_base,
        "auroc_diff": diff_obs,
        "diff_lo": float(np.percentile(diffs, 2.5)),
        "diff_hi": float(np.percentile(diffs, 97.5)),
        "boot_p_two_sided": min(p_two, 1.0),
    }, diffs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="screening_anomaly/results")
    ap.add_argument("--figures", default="screening_anomaly/figures")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    out_dir = Path(args.out).resolve()
    fig_dir = Path(args.figures).resolve()
    cache_dir = Path(__file__).resolve().parent / ".cache"

    meta = load_metadata_and_labels(root)
    splits = meta["split"].values
    y = meta["Disease_Risk"].values.astype(int)
    te = splits == "test"
    _, _, _, cams = load_variant_arrays(root, "v2_maskpad_high", "high")
    cam_cats = sorted(np.unique(cams))

    scr_preds = torch.load(cache_dir / "screening_step3_preds.pt", weights_only=False)
    anom_preds = torch.load(cache_dir / "anomaly_step3_preds.pt", weights_only=False)

    # 1. Paired bootstrap CIs for AUROC differences
    diff_rows = []
    # Standard screening: S4_dann_ft vs S0_frozen_qe
    d_std, _ = paired_auroc_diff_ci(
        y[te], scr_preds["S4_dann_ft"]["s_te"], scr_preds["S0_frozen_qe"]["s_te"], n_boot=2000, seed=SEED
    )
    diff_rows.append({"setting": "standard_screening_test", "comparison": "S4_dann_ft - S0_frozen_qe", "scope": "all_test", **d_std})
    for cam in cam_cats:
        cm = cams[te] == cam
        dc, _ = paired_auroc_diff_ci(
            y[te][cm], scr_preds["S4_dann_ft"]["s_te"][cm], scr_preds["S0_frozen_qe"]["s_te"][cm], n_boot=2000, seed=SEED
        )
        diff_rows.append({"setting": "standard_screening_test", "comparison": "S4_dann_ft - S0_frozen_qe", "scope": cam, **dc})

    # LOCO: S4_dann_qe vs S0_frozen_qe (per camera + paired bootstrap of mean across 3 cameras)
    loco_new = scr_preds["S4_dann_qe_loco"]
    loco_base = scr_preds["S0_frozen_qe_loco"]
    per_cam_diffs = []
    for i, held in enumerate(cam_cats):
        te_l = te & (cams == held)
        dl, arr_d = paired_auroc_diff_ci(
            y[te_l], loco_new[held]["s_te"], loco_base[held]["s_te"], n_boot=2000, seed=SEED + i
        )
        diff_rows.append({"setting": "loco_test", "comparison": "S4_dann_qe - S0_frozen_qe", "scope": held, **dl})
        per_cam_diffs.append(arr_d)
    mean_new = np.mean([roc_auc_score(y[te & (cams == c)], loco_new[c]["s_te"]) for c in cam_cats])
    mean_base = np.mean([roc_auc_score(y[te & (cams == c)], loco_base[c]["s_te"]) for c in cam_cats])
    mean_boot_diffs = np.mean(per_cam_diffs, axis=0)
    p_mean = float(2.0 * min((mean_boot_diffs <= 0).mean(), (mean_boot_diffs >= 0).mean()))
    diff_rows.append({
        "setting": "loco_test",
        "comparison": "S4_dann_qe - S0_frozen_qe",
        "scope": "mean_across_3_cameras",
        "n": int(te.sum()),
        "auroc_new": float(mean_new),
        "auroc_base": float(mean_base),
        "auroc_diff": float(mean_new - mean_base),
        "diff_lo": float(np.percentile(mean_boot_diffs, 2.5)),
        "diff_hi": float(np.percentile(mean_boot_diffs, 97.5)),
        "boot_p_two_sided": min(p_mean, 1.0),
    })

    diff_df = pd.DataFrame(diff_rows)
    diff_df.to_csv(out_dir / "paired_auroc_diff_ci.csv", index=False)

    # 2. Confusion matrices + PPV/NPV for selected models & baselines
    cm_rows = []
    for run_id in ("S0_frozen_qe", "S4_dann_ft"):
        d = scr_preds[run_id]
        res = confusion_ppv_npv_ci(y[te], d["s_te"], d["thr"], n_boot=1000, seed=SEED)
        cm_rows.append({"task": "screening", "model": run_id, "scope": "all_test", "threshold": d["thr"], **res})
        for cam in cam_cats:
            cm = cams[te] == cam
            rc = confusion_ppv_npv_ci(y[te][cm], d["s_te"][cm], d["thr"], n_boot=1000, seed=SEED)
            cm_rows.append({"task": "screening", "model": run_id, "scope": cam, "threshold": d["thr"], **rc})

    for run_id in ("S0_frozen_qe", "S4_dann_qe"):
        ld = scr_preds[f"{run_id}_loco"]
        for held in cam_cats:
            te_l = te & (cams == held)
            rl = confusion_ppv_npv_ci(y[te_l], ld[held]["s_te"], ld[held]["thr"], n_boot=1000, seed=SEED)
            cm_rows.append({"task": "loco_screening", "model": run_id, "scope": f"held_{held}", "threshold": ld[held]["thr"], **rl})

    ad = anom_preds["A4d_dinov2_retinal_patchcore"]
    for stype, skey, tkey in [("raw", "raw", "thr_raw"), ("quality_adjusted", "qadj", "thr_qadj")]:
        ra = confusion_ppv_npv_ci(y[te], ad[skey][te], ad[tkey], n_boot=1000, seed=SEED)
        cm_rows.append({"task": f"anomaly_{stype}", "model": "A4d_dinov2_retinal_patchcore", "scope": "all_test", "threshold": ad[tkey], **ra})
        for cam in cam_cats:
            cm = te & (cams == cam)
            rac = confusion_ppv_npv_ci(y[cm], ad[skey][cm], ad[tkey], n_boot=1000, seed=SEED)
            cm_rows.append({"task": f"anomaly_{stype}", "model": "A4d_dinov2_retinal_patchcore", "scope": cam, "threshold": ad[tkey], **rac})

    cm_df = pd.DataFrame(cm_rows)
    cm_df.to_csv(out_dir / "selected_models_confusion_ppv_npv.csv", index=False)

    # 3. Calibration metrics & reliability curves for probabilistic screening models
    cal_rows, bin_all = [], []
    cal_items = [
        ("screening", "S0_frozen_qe", "all_test", y[te], scr_preds["S0_frozen_qe"]["s_te"]),
        ("screening", "S4_dann_ft", "all_test", y[te], scr_preds["S4_dann_ft"]["s_te"]),
    ]
    for cam in cam_cats:
        cm = cams[te] == cam
        cal_items.append(("screening", "S4_dann_ft", cam, y[te][cm], scr_preds["S4_dann_ft"]["s_te"][cm]))
    for held in cam_cats:
        te_l = te & (cams == held)
        cal_items.append(("loco_screening", "S0_frozen_qe", f"held_{held}", y[te_l], scr_preds["S0_frozen_qe_loco"][held]["s_te"]))
        cal_items.append(("loco_screening", "S4_dann_qe", f"held_{held}", y[te_l], scr_preds["S4_dann_qe_loco"][held]["s_te"]))

    for task, mdl, scope, yt, pt in cal_items:
        cm_dict, b_rows = calibration_metrics(yt, pt, n_bins=10)
        cal_rows.append({"task": task, "model": mdl, "scope": scope, "n": int(len(yt)), "prevalence": float(yt.mean()), **cm_dict})
        for br in b_rows:
            bin_all.append({"task": task, "model": mdl, "scope": scope, **br})

    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(out_dir / "selected_screening_calibration.csv", index=False)
    bin_df = pd.DataFrame(bin_all)
    bin_df.to_csv(out_dir / "selected_screening_calibration_bins.csv", index=False)

    # Calibration figure (Screening all_test: S0 vs S4_dann_ft; LOCO held cameras: S4_dann_qe)
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.6), constrained_layout=True)
    for mdl, lbl, col in [
        ("S0_frozen_qe", "S0_frozen_qe", "#7f8c8d"),
        ("S4_dann_ft", "S4_dann_ft (selected)", "#2a6fb0"),
    ]:
        sub = bin_df[(bin_df.task == "screening") & (bin_df.model == mdl) & (bin_df.scope == "all_test")].dropna()
        c_row = cal_df[(cal_df.task == "screening") & (cal_df.model == mdl) & (cal_df.scope == "all_test")].iloc[0]
        axs[0].plot(sub["mean_pred"], sub["frac_pos"], "o-", color=col,
                    label=f"{lbl} (Brier={c_row['brier']:.3f}, ECE={c_row['ece_10bin']:.3f})")
    axs[0].plot([0, 1], [0, 1], "k:", alpha=0.6)
    axs[0].set_xlabel("Mean predicted probability")
    axs[0].set_ylabel("Observed Disease_Risk fraction")
    axs[0].set_title("Test Calibration: Standard Screening")
    axs[0].legend(fontsize=8, frameon=False)
    axs[0].grid(alpha=0.25)

    for held, col in zip(cam_cats, ["#d17b37", "#2c8c57", "#3b6fb6"]):
        sub = bin_df[(bin_df.task == "loco_screening") & (bin_df.model == "S4_dann_qe") & (bin_df.scope == f"held_{held}")].dropna()
        c_row = cal_df[(cal_df.task == "loco_screening") & (cal_df.model == "S4_dann_qe") & (cal_df.scope == f"held_{held}")].iloc[0]
        axs[1].plot(sub["mean_pred"], sub["frac_pos"], "o-", color=col,
                    label=f"Held {held} (Brier={c_row['brier']:.3f}, ECE={c_row['ece_10bin']:.3f})")
    axs[1].plot([0, 1], [0, 1], "k:", alpha=0.6)
    axs[1].set_xlabel("Mean predicted probability")
    axs[1].set_ylabel("Observed Disease_Risk fraction")
    axs[1].set_title("Test Calibration: LOCO S4_dann_qe")
    axs[1].legend(fontsize=8, frameon=False)
    axs[1].grid(alpha=0.25)

    fig.savefig(fig_dir / "fig_selected_calibration.png", dpi=240)
    plt.close(fig)

    print("=== 1. Paired AUROC Difference CIs ===")
    print(diff_df.round(4).to_string(index=False))
    print("\n=== 2. Confusion Matrices, PPV, NPV ===")
    print(cm_df[["task", "model", "scope", "tp", "fp", "tn", "fn", "sensitivity", "specificity", "ppv", "npv"]].round(4).to_string(index=False))
    print("\n=== 3. Calibration Metrics ===")
    print(cal_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
