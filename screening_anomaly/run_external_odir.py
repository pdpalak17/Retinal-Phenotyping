"""External test-only validation on ODIR-5K (zero training, tuning, or reselection).

Uses the SAME locked models, thresholds and preprocessing as run_external_messidor2.py.
The scoring function below is a copy of prepare_messidor2_scores with only the image source,
cache names and print messages changed. Nothing in the original files is edited.

Steps (run from the project root, after prepare_odir_labels.py):
  python screening_anomaly/run_external_odir.py --odir_img_dir "<ODIR training images>" --limit 20
        quick check: scores 20 images only, prints a summary, reads no labels
  python screening_anomaly/run_external_odir.py --odir_img_dir "<ODIR training images>" --prepare_only
        scores all images with the locked models (no labels are read)
  python screening_anomaly/run_external_odir.py --odir_img_dir "<ODIR training images>"
        reads results/odir_eye_labels.csv and writes the result tables

Primary target  : any abnormal eye (matches the RFMiD Disease_Risk definition)
Secondary target: DR eyes versus normal eyes (other diseases dropped), for comparison with Messidor-2
Run the evaluation ONCE. Do not change models, thresholds or the label rule afterwards.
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


from run_external_messidor2 import extract_v2_high_single, md5_file, patient_cluster_bootstrap  # unchanged originals


IMG_EXT = (".jpg", ".jpeg", ".png")


def list_odir_images(img_src: Path, limit=None):
    paths = sorted([p for p in Path(img_src).rglob("*") if p.suffix.lower() in IMG_EXT], key=lambda p: p.name)
    if not paths:
        raise FileNotFoundError(f"No images found under {img_src}")
    if limit:
        step = max(1, len(paths) // int(limit))
        paths = paths[::step][: int(limit)]
    return paths


@torch.no_grad()
def prepare_odir_scores(root: Path, img_src: Path, cache_dir: Path, device: torch.device, limit=None):
    tag = "odir" if limit is None else f"odir_check{limit}"
    scores_cache = cache_dir / f"{tag}_locked_scores.npz"
    if scores_cache.exists():
        d = np.load(scores_cache, allow_pickle=True)
        return {k: d[k] for k in d.files}

    img_paths = list_odir_images(img_src, limit)
    fnames = np.array([p.name for p in img_paths])

    # Check MD5 overlap against RFMiD manifest
    man_p = root / "rfmid_outputs" / "records_manifest.json"
    rfmid_md5s = {r["md5"] for r in json.loads(man_p.read_text(encoding="utf-8"))["records"]}
    m_md5s = [md5_file(p) for p in img_paths]
    md5_overlap = int(sum(m in rfmid_md5s for m in m_md5s))
    print(f"ODIR images={len(img_paths)}, MD5 overlap with RFMiD={md5_overlap}", flush=True)

    # Preprocess images (v2_maskpad_high)
    pre_cache = cache_dir / f"{tag}_v2_maskpad_high.npz"
    if pre_cache.exists():
        pd_c = np.load(pre_cache)
        rgb_384, cv_feats = pd_c["rgb_384"], pd_c["cv_feats"]
    else:
        print(f"Preprocessing {len(img_paths)} ODIR images (v2_maskpad_high)...", flush=True)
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

    # Extract frozen ImageNet MobileNetV2 embeddings on ODIR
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

    # Score ODIR on DINOv2 PatchCore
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
        "md5": np.array(m_md5s),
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
    print(f"Saved locked ODIR predictions (no labels) to {scores_cache}", flush=True)
    return out


def paired_auroc_diffs(y_t, pids, scores_by_model, base_name, n_boot=2000):
    pat_to_idx = {}
    for i, pid in enumerate(pids):
        pat_to_idx.setdefault(pid, []).append(i)
    pos_pats = [np.array(ix, dtype=int) for ix in pat_to_idx.values() if any(y_t[i] == 1 for i in ix)]
    neg_pats = [np.array(ix, dtype=int) for ix in pat_to_idx.values() if not any(y_t[i] == 1 for i in ix)]
    base = scores_by_model[base_name]
    out = []
    for mname, s_new in scores_by_model.items():
        if mname == base_name:
            continue
        rng = np.random.default_rng(SEED)
        diffs = []
        for _ in range(n_boot):
            sp = rng.integers(0, len(pos_pats), size=len(pos_pats))
            sn = rng.integers(0, len(neg_pats), size=len(neg_pats))
            idx = np.concatenate([pos_pats[i] for i in sp] + [neg_pats[i] for i in sn])
            yb = y_t[idx]
            if yb.min() == yb.max():
                continue
            diffs.append(roc_auc_score(yb, s_new[idx]) - roc_auc_score(yb, base[idx]))
        diffs = np.asarray(diffs)
        a_new, a_base = float(roc_auc_score(y_t, s_new)), float(roc_auc_score(y_t, base))
        out.append({
            "comparison": f"{mname} - {base_name}", "n_images": int(len(y_t)), "n_patients": int(len(pat_to_idx)),
            "auroc_new": a_new, "auroc_base": a_base, "auroc_diff": a_new - a_base,
            "diff_lo": float(np.percentile(diffs, 2.5)), "diff_hi": float(np.percentile(diffs, 97.5)),
            "boot_p_two_sided": float(min(2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean()), 1.0)),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--odir_img_dir", required=True, help="folder with ODIR-5K TRAINING images")
    ap.add_argument("--labels", default="screening_anomaly/results/odir_eye_labels.csv")
    ap.add_argument("--out", default="screening_anomaly/results")
    ap.add_argument("--prepare_only", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="check run: score only N images, read no labels")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(__file__).resolve().parent / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    scores = prepare_odir_scores(root, Path(args.odir_img_dir), cache_dir, device, limit=args.limit)
    names = ["probs_s0", "probs_s4_ft", "probs_s4_qe", "a4d_raw", "a4d_qadj"]
    if args.limit:
        print(f"\nCHECK RUN on {len(scores['filenames'])} images (no labels read)")
        for k in names:
            v = np.asarray(scores[k], dtype=float)
            print(f"  {k:12s} min {v.min():8.3f}  mean {v.mean():8.3f}  max {v.max():8.3f}  finite {np.isfinite(v).all()}")
        sizes = pd.Series([f"{int(w)}x{int(h)}" for w, h in zip(scores["orig_w"], scores["orig_h"])]).value_counts()
        print("  image sizes:", sizes.to_dict())
        return
    if args.prepare_only:
        print("Prepared ODIR locked scores (--prepare_only); labels not read.")
        return

    # ---------------------------------------------------------------- labels (read only now)
    lab = pd.read_csv(args.labels)
    lab["fname_lower"] = lab["filename"].astype(str).str.lower()
    fnames = [str(x) for x in scores["filenames"]]
    img_df = pd.DataFrame({
        "fname": fnames, "fname_lower": [x.lower() for x in fnames],
        "camera_res": [f"{int(w)}x{int(h)}" for w, h in zip(scores["orig_w"], scores["orig_h"])],
        "md5": [str(x) for x in scores["md5"]],
    })
    merged = img_df.merge(lab.drop_duplicates("fname_lower"), on="fname_lower", how="left")
    valid = merged["abnormal"].notna().values
    dr_mask = valid & ((merged["dr_eye"].fillna(0).values == 1) | (merged["abnormal"].fillna(1).values == 0))
    md5_dup_images = int(img_df["md5"].duplicated(keep=False).sum())

    audit = {
        "dataset": "ODIR-5K (training annotations only)",
        "images_scored": len(img_df),
        "images_without_label_row": int(merged["filename"].isna().sum()),
        "label_rows_without_scored_image": int((~lab["fname_lower"].isin(set(img_df["fname_lower"]))).sum()),
        "label_status_counts_of_scored": merged["label_status"].value_counts(dropna=False).to_dict(),
        "evaluable_eyes": int(valid.sum()),
        "evaluable_patients": int(merged.loc[valid, "patient_id"].nunique()),
        "abnormal_eyes": int((merged.loc[valid, "abnormal"] == 1).sum()),
        "normal_eyes": int((merged.loc[valid, "abnormal"] == 0).sum()),
        "dr_comparison_eyes": int(dr_mask.sum()),
        "dr_eyes": int((merged.loc[dr_mask, "dr_eye"] == 1).sum()),
        "md5_overlap_with_rfmid": int(scores["md5_overlap_with_rfmid"][0]),
        "md5_duplicate_images_within_odir": md5_dup_images,
        "image_size_counts": img_df["camera_res"].value_counts().head(20).to_dict(),
        "target_caveat": (
            "Labels are eye-level and come from diagnostic keywords by a fixed rule (see "
            "prepare_odir_labels.py). 'abnormal' = any finding other than 'normal fundus'. "
            "The DR comparison uses keyword 'retinopathy' (excluding hypertensive and chorio-) and may include "
            "non-diabetic retinopathies."
        ),
    }
    (out_dir / "external_odir_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    models_spec = [
        ("S0_frozen_qe", "screening", "probs_s0", "thr_s0", True),
        ("S4_dann_ft", "screening", "probs_s4_ft", "thr_s4_ft", True),
        ("S4_dann_qe_all3cams", "screening", "probs_s4_qe", "thr_s4_qe", True),
        ("A4d_dinov2_retinal_patchcore_raw", "anomaly_raw", "a4d_raw", "thr_a4d_raw", False),
        ("A4d_dinov2_retinal_patchcore_qadj", "anomaly_qadj", "a4d_qadj", "thr_a4d_qadj", False),
    ]
    targets = [
        ("primary_any_abnormal", valid, merged["abnormal"].values),
        ("secondary_DR_vs_normal", dr_mask, merged["dr_eye"].values),
    ]
    rows, diff_rows, size_rows = [], [], []
    for tname, mask, yfull in targets:
        y_t = yfull[mask].astype(int)
        pids = merged.loc[mask, "patient_id"].values
        sc_by = {m: np.asarray(scores[k])[mask] for m, _, k, _, _ in models_spec}
        for mname, task, k, thr_k, is_prob in models_spec:
            res = patient_cluster_bootstrap(y_t, sc_by[mname], pids, float(scores[thr_k][0]), is_prob, n_boot=1000, seed=SEED)
            rows.append({"dataset": "ODIR-5K", "target": tname, "model": mname, "task": task, **res})
        for r in paired_auroc_diffs(y_t, pids, {m: sc_by[m] for m in ("S0_frozen_qe", "S4_dann_ft", "S4_dann_qe_all3cams")}, "S0_frozen_qe"):
            diff_rows.append({"dataset": "ODIR-5K", "target": tname, **r})
        if tname == "primary_any_abnormal":
            cams = merged.loc[mask, "camera_res"].values
            for cam in pd.Series(cams).value_counts().index:
                sel = cams == cam
                n_pos, n_neg = int(y_t[sel].sum()), int((1 - y_t[sel]).sum())
                if sel.sum() < 150 or n_pos < 25 or n_neg < 25:
                    continue
                for mname, task, k, thr_k, is_prob in models_spec:
                    res = patient_cluster_bootstrap(y_t[sel], sc_by[mname][sel], pids[sel], float(scores[thr_k][0]), False, n_boot=300, seed=SEED)
                    size_rows.append({"dataset": "ODIR-5K", "target": tname, "camera_res": cam, "model": mname,
                                      "n_images": int(sel.sum()), "n_pos": n_pos, "n_neg": n_neg,
                                      "auroc": res["auroc"], "auroc_lo": res["auroc_lo"], "auroc_hi": res["auroc_hi"],
                                      "sensitivity": res["sensitivity"], "specificity": res["specificity"]})

    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_dir / "external_odir_results.csv", index=False)
    pd.DataFrame(diff_rows).to_csv(out_dir / "external_odir_paired_diff_ci.csv", index=False)
    pd.DataFrame(size_rows).to_csv(out_dir / "external_odir_by_size.csv", index=False)

    print(json.dumps(audit, indent=2))
    print("\n=== External Validation: ODIR-5K ===")
    print(df_out[["target", "model", "n_images", "n_patients", "auroc", "auroc_lo", "auroc_hi", "sensitivity", "specificity", "ppv", "npv", "brier", "ece_10bin"]].round(3).to_string(index=False))
    print("\n=== Paired AUROC differences vs S0_frozen_qe ===")
    print(pd.DataFrame(diff_rows).round(3).to_string(index=False))
    if size_rows:
        print("\n=== AUROC by image size (primary target) ===")
        print(pd.DataFrame(size_rows)[["camera_res", "model", "n_images", "n_pos", "auroc", "auroc_lo", "auroc_hi"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
