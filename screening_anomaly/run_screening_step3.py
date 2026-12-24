"""Step 3 Screening Ablations (one change at a time, same splits & SEED=42).

Phases:
  --phase select     Fit on train, tune & select strictly on val (and val_train_cams
                     for LOCO). Saves predictions to local .cache/ and writes ONLY
                     validation leaderboards + val_selection.json (no test metrics).
  --phase eval_test  Evaluate all locked runs on the frozen test set (overall and
                     per-camera) and LOCO held-out test cameras with 95% CIs and
                     thresholds fixed on val at 95% target sensitivity.

Runs:
  S0_frozen_qe       Baseline E5 frozen MobileNetV2 (PCA-64) + quality biomarkers
  S0b_frozen_emb     Baseline E5 frozen MobileNetV2 (PCA-64) image-only comparator
  S1_harmonized_qe   + Embedding & biomarker per-camera harmonization (tau tuned on val)
  S2_partial_ft      + Partial fine-tuning of MobileNetV2 (features[14:] + head, flips only)
  S2_partial_ft_qe   S2 fine-tuned embeddings + quality biomarkers
  S3_camera_aug_ft   + Camera-robust augmentations (color/gamma/blur/resolution jitter)
  S3_camera_aug_qe   S3 fine-tuned embeddings + quality biomarkers
  S4_dann_ft         + Domain-adversarial training (GRL predicting camera) on S3
  S4_dann_qe         S4 fine-tuned embeddings + quality biomarkers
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    CV_FEATURE_NAMES,
    QUAL_COLS,
    SEED,
    evaluate_binary_with_ci,
    find_threshold_for_sensitivity,
    harmonize_features,
    impute_from_fit,
    load_metadata_and_labels,
    load_variant_arrays,
)


def set_seed(seed: int = SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tune_lr(Xtr, ytr, Xva, yva):
    best_auc, best_C, best_m = -1.0, 0.1, None
    for C in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0):
        m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced", random_state=SEED).fit(Xtr, ytr)
        auc = float(roc_auc_score(yva, m.predict_proba(Xva)[:, 1]))
        if auc > best_auc:
            best_auc, best_C, best_m = auc, C, m
    return best_m, best_C, best_auc


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


class PartialMobileNetDANN(nn.Module):
    def __init__(self, n_cams: int = 3, freeze_until: int = 14):
        super().__init__()
        backbone = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        self.features = backbone.features
        for idx, layer in enumerate(self.features):
            if idx < freeze_until:
                for p in layer.parameters():
                    p.requires_grad = False
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(1280, 1))
        self.domain_head = nn.Sequential(
            nn.Linear(1280, 128), nn.SiLU(), nn.Dropout(0.2), nn.Linear(128, n_cams)
        )

    def encode(self, x):
        f = self.features(x).mean(dim=(2, 3))
        return f

    def forward(self, x, adv_lambda: float = 0.0):
        f = self.encode(x)
        logit = self.head(f).squeeze(1)
        dom_logit = self.domain_head(GradReverse.apply(f, adv_lambda)) if adv_lambda > 0 else None
        return logit, dom_logit, F.normalize(f, dim=1)


def apply_camera_robust_batch(x: torch.Tensor) -> torch.Tensor:
    """Differentiable GPU camera-robust augmentations (x in [0, 1], shape B,3,H,W)."""
    B, _, H, W = x.shape
    device = x.device
    # Preserve black outside FOV roughly via mask
    fov = (x.amax(dim=1, keepdim=True) > 0.03).float()

    # Random brightness & contrast & gamma
    bright = (torch.rand(B, 1, 1, 1, device=device) - 0.5) * 0.24
    contrast = 0.8 + torch.rand(B, 1, 1, 1, device=device) * 0.4
    gamma = 0.8 + torch.rand(B, 1, 1, 1, device=device) * 0.4
    # Per-channel subtle color gain shift simulating camera white balance
    ch_gain = 0.88 + torch.rand(B, 3, 1, 1, device=device) * 0.24
    x = torch.clamp(x, 1e-4, 1.0) ** gamma
    mean = x.mean(dim=(2, 3), keepdim=True)
    x = (x - mean) * contrast + mean + bright
    x = torch.clamp(x * ch_gain, 0.0, 1.0)

    # Random downsampling-upsampling jitter on half the batch (simulates 2048/2144 vs 4288 res)
    do_res = torch.rand(B, device=device) < 0.5
    if do_res.any():
        scale_sz = int(torch.randint(160, 320, (1,)).item())
        sub = F.interpolate(x[do_res], size=(scale_sz, scale_sz), mode="bilinear", align_corners=False)
        x[do_res] = F.interpolate(sub, size=(H, W), mode="bilinear", align_corners=False)

    # Random mild Gaussian-like box blur on 35% of images
    do_blur = torch.rand(B, device=device) < 0.35
    if do_blur.any():
        x[do_blur] = F.avg_pool2d(x[do_blur], kernel_size=3, stride=1, padding=1)

    return torch.clamp(x * fov, 0.0, 1.0)


def train_partial_mobilenet(rgb_img, y, cam_idx, tr_mask, va_mask, device,
                            camera_aug: bool = False, adv_weight: float = 0.0,
                            epochs: int = 12, batch_size: int = 16, lr: float = 2e-4):
    """Partial fine-tuning of MobileNetV2 (last 5 blocks + head). Early stopped by val AUROC."""
    set_seed(SEED)
    tr_idx = np.where(tr_mask)[0]
    va_idx = np.where(va_mask)[0]
    n_cams = int(cam_idx[tr_mask].max() + 1)

    model = PartialMobileNetDANN(n_cams=n_cams, freeze_until=14).to(device)
    pos_w = torch.tensor([(y[tr_mask] == 0).sum() / max((y[tr_mask] == 1).sum(), 1)],
                         dtype=torch.float32, device=device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    ce = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    best_auc, best_state = -1.0, None
    g = torch.Generator().manual_seed(SEED)

    for ep in range(1, epochs + 1):
        model.train()
        perm = tr_idx[torch.randperm(len(tr_idx), generator=g).numpy()]
        p_prog = ep / epochs
        lam = adv_weight * (2.0 / (1.0 + np.exp(-10.0 * p_prog)) - 1.0) if adv_weight > 0 else 0.0
        for s in range(0, len(perm), batch_size):
            idx = perm[s:s + batch_size]
            if len(idx) < 2:
                continue
            x = torch.from_numpy(rgb_img[idx]).permute(0, 3, 1, 2).float().div(255.0).to(device)
            # Random flips
            fl_h = torch.rand(len(idx), device=device) < 0.5
            x = torch.where(fl_h.view(-1, 1, 1, 1), x.flip(3), x)
            fl_v = torch.rand(len(idx), device=device) < 0.5
            x = torch.where(fl_v.view(-1, 1, 1, 1), x.flip(2), x)
            if camera_aug:
                x = apply_camera_robust_batch(x)
            xn = (x - mean) / std
            yb = torch.from_numpy(y[idx]).float().to(device)
            cb = torch.from_numpy(cam_idx[idx]).long().to(device)

            opt.zero_grad()
            logit, dom_logit, _ = model(xn, adv_lambda=lam)
            loss = bce(logit, yb)
            if dom_logit is not None:
                loss = loss + ce(dom_logit, cb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
        sched.step()

        model.eval()
        va_scores = []
        with torch.no_grad():
            for s in range(0, len(va_idx), batch_size):
                idx = va_idx[s:s + batch_size]
                x = torch.from_numpy(rgb_img[idx]).permute(0, 3, 1, 2).float().div(255.0).to(device)
                xn = (x - mean) / std
                logit, _, _ = model(xn, adv_lambda=0.0)
                va_scores.append(torch.sigmoid(logit).cpu().numpy())
        va_scores = np.concatenate(va_scores)
        val_auc = float(roc_auc_score(y[va_idx], va_scores))
        if val_auc > best_auc:
            best_auc = val_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    n = len(rgb_img)
    probs = np.empty(n, dtype=np.float64)
    embs = np.empty((n, 1280), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, n, batch_size):
            idx = np.arange(s, min(s + batch_size, n))
            x = torch.from_numpy(rgb_img[idx]).permute(0, 3, 1, 2).float().div(255.0).to(device)
            xn = (x - mean) / std
            logit, _, emb = model(xn, adv_lambda=0.0)
            probs[idx] = torch.sigmoid(logit).cpu().numpy()
            embs[idx] = emb.cpu().numpy()
    return probs, embs, best_auc


def run_select(root: Path, cache_dir: Path, out_dir: Path, device: torch.device):
    meta = load_metadata_and_labels(root)
    splits = meta["split"].values
    y = meta["Disease_Risk"].values.astype(int)
    tr, va, te = splits == "train", splits == "val", splits == "test"

    _, rgb_emb, cv_feats, cams = load_variant_arrays(root, "v2_maskpad_high", "high")
    df_cv = pd.DataFrame(cv_feats, columns=CV_FEATURE_NAMES)
    Q_raw = df_cv[QUAL_COLS].values.astype(np.float64)

    # Raw MobileNetV2 embeddings (no cross-camera gain leak) cached by baseline script
    emb_raw_p = cache_dir / "E5_raw_mobilenet_embs.npy"
    emb_raw = np.load(emb_raw_p).astype(np.float64)
    # Train-gained MobileNetV2 embeddings from E5
    emb_trgain = np.load(root / "rfmid_outputs" / "v2_maskpad_high" / "mobilenetv2_embs.npy").astype(np.float64)

    cam_cats = sorted(np.unique(cams))
    preds_store = {}  # saved locally in .cache for eval_test phase
    val_rows = []
    loco_val_rows = []

    # ---- S0 & S0b: Corrected frozen baseline
    Q_imp = impute_from_fit(Q_raw, tr)
    Q_sc = StandardScaler().fit(Q_imp[tr]).transform(Q_imp)
    E_sc = StandardScaler().fit(emb_trgain[tr]).transform(emb_trgain)
    E_pca = PCA(64, random_state=SEED).fit(E_sc[tr]).transform(E_sc)

    for run_id, X in [("S0_frozen_qe", np.hstack([Q_sc, E_pca])), ("S0b_frozen_emb", E_pca)]:
        m, c_val, v_auc = tune_lr(X[tr], y[tr], X[va], y[va])
        s_va, s_te = m.predict_proba(X[va])[:, 1], m.predict_proba(X[te])[:, 1]
        thr, vs, vsp = find_threshold_for_sensitivity(y[va], s_va, 0.95)
        val_rows.append({"run": run_id, "tuned_param": f"C={c_val}", "val_auroc": v_auc,
                         "val_sens": vs, "val_spec": vsp})
        preds_store[run_id] = {"s_va": s_va, "s_te": s_te, "thr": thr}

        # LOCO
        loco_aucs = []
        loco_data = {}
        for held in cam_cats:
            tr_l, va_l, te_l = tr & (cams != held), va & (cams != held), te & (cams == held)
            Ql = StandardScaler().fit(impute_from_fit(Q_raw, tr_l)[tr_l]).transform(impute_from_fit(Q_raw, tr_l))
            El = StandardScaler().fit(emb_raw[tr_l]).transform(emb_raw)
            El = PCA(64, random_state=SEED).fit(El[tr_l]).transform(El)
            Xl = np.hstack([Ql, El]) if run_id == "S0_frozen_qe" else El
            ml, cl, vl_auc = tune_lr(Xl[tr_l], y[tr_l], Xl[va_l], y[va_l])
            svl, stl = ml.predict_proba(Xl[va_l])[:, 1], ml.predict_proba(Xl[te_l])[:, 1]
            thrl, vsl, vspl = find_threshold_for_sensitivity(y[va_l], svl, 0.95)
            loco_aucs.append(vl_auc)
            loco_data[held] = {"s_te": stl, "thr": thrl, "val_auroc": vl_auc, "val_sens": vsl, "val_spec": vspl}
            loco_val_rows.append({"run": run_id, "held_out_camera": held, "val_train_cams_auroc": vl_auc,
                                  "val_sens": vsl, "val_spec": vspl})
        preds_store[f"{run_id}_loco"] = loco_data

    # ---- S1: Embedding + quality per-camera harmonization (tau tuned on val)
    best_tau, best_s1_auc, best_s1_tup = None, -1.0, None
    for tau in (10.0, 30.0, 100.0):
        Qh = harmonize_features(Q_imp, cams, tr, tau=tau)
        Qh = StandardScaler().fit(Qh[tr]).transform(Qh)
        Eh = harmonize_features(emb_trgain, cams, tr, tau=tau)
        Eh = StandardScaler().fit(Eh[tr]).transform(Eh)
        Eh = PCA(64, random_state=SEED).fit(Eh[tr]).transform(Eh)
        X1 = np.hstack([Qh, Eh])
        m1, c1, v_auc1 = tune_lr(X1[tr], y[tr], X1[va], y[va])
        if v_auc1 > best_s1_auc:
            best_s1_auc = v_auc1
            best_tau = tau
            best_s1_tup = (m1.predict_proba(X1[va])[:, 1], m1.predict_proba(X1[te])[:, 1], c1)
    s_va1, s_te1, c1 = best_s1_tup
    thr1, vs1, vsp1 = find_threshold_for_sensitivity(y[va], s_va1, 0.95)
    val_rows.append({"run": "S1_harmonized_qe", "tuned_param": f"tau={best_tau},C={c1}",
                     "val_auroc": best_s1_auc, "val_sens": vs1, "val_spec": vsp1})
    preds_store["S1_harmonized_qe"] = {"s_va": s_va1, "s_te": s_te1, "thr": thr1}

    # S1 LOCO (harmonization fitted ONLY on non-held training cameras; unseen camera uses global train stats)
    loco_s1 = {}
    for held in cam_cats:
        tr_l, va_l, te_l = tr & (cams != held), va & (cams != held), te & (cams == held)
        best_l_auc, best_l_dat = -1.0, None
        for tau in (10.0, 30.0, 100.0):
            Qlh = harmonize_features(impute_from_fit(Q_raw, tr_l), cams, tr_l, tau=tau)
            Qlh = StandardScaler().fit(Qlh[tr_l]).transform(Qlh)
            Elh = harmonize_features(emb_raw, cams, tr_l, tau=tau)
            Elh = StandardScaler().fit(Elh[tr_l]).transform(Elh)
            Elh = PCA(64, random_state=SEED).fit(Elh[tr_l]).transform(Elh)
            Xlh = np.hstack([Qlh, Elh])
            ml, cl, vl_auc = tune_lr(Xlh[tr_l], y[tr_l], Xlh[va_l], y[va_l])
            if vl_auc > best_l_auc:
                best_l_auc = vl_auc
                svl, stl = ml.predict_proba(Xlh[va_l])[:, 1], ml.predict_proba(Xlh[te_l])[:, 1]
                thrl, vsl, vspl = find_threshold_for_sensitivity(y[va_l], svl, 0.95)
                best_l_dat = {"s_te": stl, "thr": thrl, "val_auroc": vl_auc, "val_sens": vsl, "val_spec": vspl}
        loco_s1[held] = best_l_dat
        loco_val_rows.append({"run": "S1_harmonized_qe", "held_out_camera": held,
                              "val_train_cams_auroc": best_l_dat["val_auroc"],
                              "val_sens": best_l_dat["val_sens"], "val_spec": best_l_dat["val_spec"]})
    preds_store["S1_harmonized_qe_loco"] = loco_s1

    # ---- S2, S3, S4: Neural partial fine-tuning -> + camera-robust aug -> + DANN
    cam_to_id = {c: i for i, c in enumerate(cam_cats)}
    cam_ids = np.array([cam_to_id[c] for c in cams])

    # Run S2 (partial FT, flips only) and S3 (partial FT + camera-robust aug)
    neural_configs = [
        ("S2_partial_ft", False, 0.0),
        ("S3_camera_aug_ft", True, 0.0),
    ]
    for run_id, cam_aug, adv_w in neural_configs:
        print(f"Training {run_id} (full split)...", flush=True)
        probs, ft_embs, _ = train_partial_mobilenet(
            rgb_emb, y, cam_ids, tr, va, device, camera_aug=cam_aug, adv_weight=adv_w
        )
        s_va, s_te = probs[va], probs[te]
        thr, vs, vsp = find_threshold_for_sensitivity(y[va], s_va, 0.95)
        v_auc = float(roc_auc_score(y[va], s_va))
        val_rows.append({"run": run_id, "tuned_param": "epochs<=12,lr=2e-4", "val_auroc": v_auc,
                         "val_sens": vs, "val_spec": vsp})
        preds_store[run_id] = {"s_va": s_va, "s_te": s_te, "thr": thr}

        # Combine fine-tuned embeddings with quality biomarkers
        E_ft_sc = StandardScaler().fit(ft_embs[tr]).transform(ft_embs)
        E_ft_pca = PCA(64, random_state=SEED).fit(E_ft_sc[tr]).transform(E_ft_sc)
        X_qe = np.hstack([Q_sc, E_ft_pca])
        m_qe, c_qe, v_auc_qe = tune_lr(X_qe[tr], y[tr], X_qe[va], y[va])
        sv_qe, st_qe = m_qe.predict_proba(X_qe[va])[:, 1], m_qe.predict_proba(X_qe[te])[:, 1]
        thr_qe, vs_qe, vsp_qe = find_threshold_for_sensitivity(y[va], sv_qe, 0.95)
        qe_id = run_id.replace("_ft", "_qe")
        val_rows.append({"run": qe_id, "tuned_param": f"C={c_qe}", "val_auroc": v_auc_qe,
                         "val_sens": vs_qe, "val_spec": vsp_qe})
        preds_store[qe_id] = {"s_va": sv_qe, "s_te": st_qe, "thr": thr_qe}

        # LOCO for neural run & +qe
        loco_n, loco_nqe = {}, {}
        for held in cam_cats:
            print(f"  LOCO {run_id} held_out={held}...", flush=True)
            tr_l, va_l, te_l = tr & (cams != held), va & (cams != held), te & (cams == held)
            # Re-index only training cameras 0..1
            tr_cams = sorted(np.unique(cams[tr_l]))
            cid_l = np.array([tr_cams.index(c) if c in tr_cams else 0 for c in cams])
            pr_l, emb_l, _ = train_partial_mobilenet(
                rgb_emb, y, cid_l, tr_l, va_l, device, camera_aug=cam_aug, adv_weight=adv_w
            )
            svl, stl = pr_l[va_l], pr_l[te_l]
            thrl, vsl, vspl = find_threshold_for_sensitivity(y[va_l], svl, 0.95)
            vl_auc = float(roc_auc_score(y[va_l], svl))
            loco_n[held] = {"s_te": stl, "thr": thrl, "val_auroc": vl_auc, "val_sens": vsl, "val_spec": vspl}
            loco_val_rows.append({"run": run_id, "held_out_camera": held, "val_train_cams_auroc": vl_auc,
                                  "val_sens": vsl, "val_spec": vspl})

            Ql = StandardScaler().fit(impute_from_fit(Q_raw, tr_l)[tr_l]).transform(impute_from_fit(Q_raw, tr_l))
            El = StandardScaler().fit(emb_l[tr_l]).transform(emb_l)
            El = PCA(64, random_state=SEED).fit(El[tr_l]).transform(El)
            X_lqe = np.hstack([Ql, El])
            ml_qe, _, vl_auc_qe = tune_lr(X_lqe[tr_l], y[tr_l], X_lqe[va_l], y[va_l])
            svl_q, stl_q = ml_qe.predict_proba(X_lqe[va_l])[:, 1], ml_qe.predict_proba(X_lqe[te_l])[:, 1]
            thrl_q, vsl_q, vspl_q = find_threshold_for_sensitivity(y[va_l], svl_q, 0.95)
            loco_nqe[held] = {"s_te": stl_q, "thr": thrl_q, "val_auroc": vl_auc_qe, "val_sens": vsl_q, "val_spec": vspl_q}
            loco_val_rows.append({"run": qe_id, "held_out_camera": held, "val_train_cams_auroc": vl_auc_qe,
                                  "val_sens": vsl_q, "val_spec": vspl_q})
        preds_store[f"{run_id}_loco"] = loco_n
        preds_store[f"{qe_id}_loco"] = loco_nqe

    # ---- S4: Domain-adversarial training (GRL) on top of S3 (or S2 if S3 didn't help on val)
    s2_v = [r["val_auroc"] for r in val_rows if r["run"] == "S2_partial_ft"][0]
    s3_v = [r["val_auroc"] for r in val_rows if r["run"] == "S3_camera_aug_ft"][0]
    use_aug_for_s4 = s3_v >= s2_v

    best_lam, best_s4_auc, best_s4_res = None, -1.0, None
    for lam in (0.1, 0.3):
        print(f"Training S4_dann_ft (camera_aug={use_aug_for_s4}, adv_weight={lam})...", flush=True)
        probs4, embs4, _ = train_partial_mobilenet(
            rgb_emb, y, cam_ids, tr, va, device, camera_aug=use_aug_for_s4, adv_weight=lam
        )
        v_auc4 = float(roc_auc_score(y[va], probs4[va]))
        if v_auc4 > best_s4_auc:
            best_s4_auc = v_auc4
            best_lam = lam
            best_s4_res = (probs4, embs4)
    probs4, embs4 = best_s4_res
    s_va4, s_te4 = probs4[va], probs4[te]
    thr4, vs4, vsp4 = find_threshold_for_sensitivity(y[va], s_va4, 0.95)
    val_rows.append({"run": "S4_dann_ft", "tuned_param": f"cam_aug={use_aug_for_s4},lam={best_lam}",
                     "val_auroc": best_s4_auc, "val_sens": vs4, "val_spec": vsp4})
    preds_store["S4_dann_ft"] = {"s_va": s_va4, "s_te": s_te4, "thr": thr4}

    E4_sc = StandardScaler().fit(embs4[tr]).transform(embs4)
    E4_pca = PCA(64, random_state=SEED).fit(E4_sc[tr]).transform(E4_sc)
    X4_qe = np.hstack([Q_sc, E4_pca])
    m4_qe, c4_qe, v4_auc_qe = tune_lr(X4_qe[tr], y[tr], X4_qe[va], y[va])
    sv4_q, st4_q = m4_qe.predict_proba(X4_qe[va])[:, 1], m4_qe.predict_proba(X4_qe[te])[:, 1]
    thr4_q, vs4_q, vsp4_q = find_threshold_for_sensitivity(y[va], sv4_q, 0.95)
    val_rows.append({"run": "S4_dann_qe", "tuned_param": f"lam={best_lam},C={c4_qe}",
                     "val_auroc": v4_auc_qe, "val_sens": vs4_q, "val_spec": vsp4_q})
    preds_store["S4_dann_qe"] = {"s_va": sv4_q, "s_te": st4_q, "thr": thr4_q}

    loco_4, loco_4qe = {}, {}
    for held in cam_cats:
        print(f"  LOCO S4_dann_ft held_out={held}...", flush=True)
        tr_l, va_l, te_l = tr & (cams != held), va & (cams != held), te & (cams == held)
        tr_cams = sorted(np.unique(cams[tr_l]))
        cid_l = np.array([tr_cams.index(c) if c in tr_cams else 0 for c in cams])
        best_l_auc, best_l_out = -1.0, None
        for lam in (0.1, 0.3):
            pr_l, emb_l, _ = train_partial_mobilenet(
                rgb_emb, y, cid_l, tr_l, va_l, device, camera_aug=use_aug_for_s4, adv_weight=lam
            )
            vl_auc = float(roc_auc_score(y[va_l], pr_l[va_l]))
            if vl_auc > best_l_auc:
                best_l_auc = vl_auc
                best_l_out = (pr_l, emb_l)
        pr_l, emb_l = best_l_out
        svl, stl = pr_l[va_l], pr_l[te_l]
        thrl, vsl, vspl = find_threshold_for_sensitivity(y[va_l], svl, 0.95)
        loco_4[held] = {"s_te": stl, "thr": thrl, "val_auroc": best_l_auc, "val_sens": vsl, "val_spec": vspl}
        loco_val_rows.append({"run": "S4_dann_ft", "held_out_camera": held, "val_train_cams_auroc": best_l_auc,
                              "val_sens": vsl, "val_spec": vspl})

        Ql = StandardScaler().fit(impute_from_fit(Q_raw, tr_l)[tr_l]).transform(impute_from_fit(Q_raw, tr_l))
        El = StandardScaler().fit(emb_l[tr_l]).transform(emb_l)
        El = PCA(64, random_state=SEED).fit(El[tr_l]).transform(El)
        X_lqe = np.hstack([Ql, El])
        ml_qe, _, vl_auc_qe = tune_lr(X_lqe[tr_l], y[tr_l], X_lqe[va_l], y[va_l])
        svl_q, stl_q = ml_qe.predict_proba(X_lqe[va_l])[:, 1], ml_qe.predict_proba(X_lqe[te_l])[:, 1]
        thrl_q, vsl_q, vspl_q = find_threshold_for_sensitivity(y[va_l], svl_q, 0.95)
        loco_4qe[held] = {"s_te": stl_q, "thr": thrl_q, "val_auroc": vl_auc_qe, "val_sens": vsl_q, "val_spec": vspl_q}
        loco_val_rows.append({"run": "S4_dann_qe", "held_out_camera": held, "val_train_cams_auroc": vl_auc_qe,
                              "val_sens": vsl_q, "val_spec": vspl_q})
    preds_store["S4_dann_ft_loco"] = loco_4
    preds_store["S4_dann_qe_loco"] = loco_4qe

    # Persist predictions locally (gitignored) and save validation-only leaderboards
    torch.save(preds_store, cache_dir / "screening_step3_preds.pt")
    val_df = pd.DataFrame(val_rows).sort_values("val_auroc", ascending=False)
    val_df.to_csv(out_dir / "screening_step3_val_leaderboard.csv", index=False)
    loco_val_df = pd.DataFrame(loco_val_rows)
    loco_val_df.to_csv(out_dir / "screening_step3_loco_val_leaderboard.csv", index=False)

    loco_val_mean = loco_val_df.groupby("run", as_index=False)["val_train_cams_auroc"].mean().sort_values(
        "val_train_cams_auroc", ascending=False
    )
    sel = {
        "selected_screening_run_by_val": str(val_df.iloc[0]["run"]),
        "selected_screening_val_auroc": float(val_df.iloc[0]["val_auroc"]),
        "selected_loco_run_by_val": str(loco_val_mean.iloc[0]["run"]),
        "selected_loco_val_mean_auroc": float(loco_val_mean.iloc[0]["val_train_cams_auroc"]),
        "note": "Model selection locked strictly on validation before evaluating test.",
    }
    (out_dir / "screening_val_selection.json").write_text(json.dumps(sel, indent=2), encoding="utf-8")
    print("\n=== Validation Leaderboard (Screening) ===")
    print(val_df.to_string(index=False))
    print("\n=== Validation Leaderboard (LOCO mean across train cameras) ===")
    print(loco_val_mean.to_string(index=False))
    print("\nLocked selection:", json.dumps(sel, indent=2), flush=True)


def run_eval_test(root: Path, cache_dir: Path, out_dir: Path):
    meta = load_metadata_and_labels(root)
    splits = meta["split"].values
    y = meta["Disease_Risk"].values.astype(int)
    te = splits == "test"
    _, _, cv_feats, cams = load_variant_arrays(root, "v2_maskpad_high", "high")
    cam_cats = sorted(np.unique(cams))

    preds_store = torch.load(cache_dir / "screening_step3_preds.pt", weights_only=False)
    val_df = pd.read_csv(out_dir / "screening_step3_val_leaderboard.csv").set_index("run")
    sel = json.loads((out_dir / "screening_val_selection.json").read_text(encoding="utf-8"))

    run_order = [
        "S0_frozen_qe", "S0b_frozen_emb", "S1_harmonized_qe",
        "S2_partial_ft", "S2_partial_qe",
        "S3_camera_aug_ft", "S3_camera_aug_qe",
        "S4_dann_ft", "S4_dann_qe",
    ]
    test_rows, per_cam_rows, loco_rows = [], [], []
    for run_id in run_order:
        d = preds_store[run_id]
        res = evaluate_binary_with_ci(y[te], d["s_te"], d["thr"], n_boot=1000, seed=SEED)
        vr = val_df.loc[run_id]
        test_rows.append({
            "run": run_id,
            "val_selected": run_id == sel["selected_screening_run_by_val"],
            "tuned_param": vr["tuned_param"],
            "val_auroc": float(vr["val_auroc"]),
            "val_sens": float(vr["val_sens"]),
            "val_spec": float(vr["val_spec"]),
            **res,
        })
        for cam in cam_cats:
            cm = cams[te] == cam
            res_c = evaluate_binary_with_ci(y[te][cm], d["s_te"][cm], d["thr"], n_boot=1000, seed=SEED)
            per_cam_rows.append({"run": run_id, "camera": cam, **res_c})

        ld = preds_store[f"{run_id}_loco"]
        for held in cam_cats:
            te_l = te & (cams == held)
            hd = ld[held]
            res_l = evaluate_binary_with_ci(y[te_l], hd["s_te"], hd["thr"], n_boot=1000, seed=SEED)
            loco_rows.append({
                "run": run_id,
                "val_selected_loco": run_id == sel["selected_loco_run_by_val"],
                "held_out_camera": held,
                "val_train_cams_auroc": hd["val_auroc"],
                "val_sens": hd["val_sens"],
                "val_spec": hd["val_spec"],
                **res_l,
            })

    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(out_dir / "screening_step3_test.csv", index=False)
    pd.DataFrame(per_cam_rows).to_csv(out_dir / "screening_step3_test_per_camera.csv", index=False)
    loco_df = pd.DataFrame(loco_rows)
    loco_df.to_csv(out_dir / "screening_step3_loco_test.csv", index=False)
    loco_mean = loco_df.groupby(["run", "val_selected_loco"], as_index=False).agg(
        mean_test_auroc=("auroc", "mean"),
        mean_test_ap=("ap", "mean"),
        mean_test_sensitivity=("sensitivity", "mean"),
        mean_test_specificity=("specificity", "mean"),
    )
    loco_mean.to_csv(out_dir / "screening_step3_loco_mean.csv", index=False)
    print("\n=== Step 3 Screening Test Results ===")
    print(test_df[["run", "val_selected", "val_auroc", "auroc", "ap", "sensitivity", "specificity"]].round(4).to_string(index=False))
    print("\n=== Step 3 LOCO Mean Test Results ===")
    print(loco_mean.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="screening_anomaly/results")
    ap.add_argument("--phase", choices=["select", "eval_test"], required=True)
    args = ap.parse_args()

    root = Path(args.root).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(__file__).resolve().parent / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.phase == "select":
        run_select(root, cache_dir, out_dir, device)
    else:
        run_eval_test(root, cache_dir, out_dir)


if __name__ == "__main__":
    main()
