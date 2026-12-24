"""Re-run S4_dann_ft (all 3 RFMiD cameras) with identical code/seed/splits/hyperparams
to save its checkpoint, and verify RFMiD val/test predictions match cached results
within 0.002 AUROC before any external validation touches Messidor-2 labels.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    CV_FEATURE_NAMES,
    QUAL_COLS,
    SEED,
    find_threshold_for_sensitivity,
    impute_from_fit,
    load_metadata_and_labels,
    load_variant_arrays,
)
from run_screening_step3 import PartialMobileNetDANN, apply_camera_robust_batch, set_seed


def train_and_save_s4(rgb_img, y, cam_idx, tr_mask, va_mask, device,
                      camera_aug=True, adv_weight=0.1, epochs=12, batch_size=16, lr=2e-4):
    """Identical training loop to run_screening_step3.train_partial_mobilenet, also returning best_state."""
    set_seed(SEED)
    tr_idx = np.where(tr_mask)[0]
    va_idx = np.where(va_mask)[0]
    n_cams = int(cam_idx[tr_mask].max() + 1)

    model = PartialMobileNetDANN(n_cams=n_cams, freeze_until=14).to(device)
    pos_w = torch.tensor([(y[tr_mask] == 0).sum() / max((y[tr_mask] == 1).sum(), 1)],
                         dtype=torch.float32, device=device)
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    ce = torch.nn.CrossEntropyLoss()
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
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
    return probs, embs, best_state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    cache_dir = Path(__file__).resolve().parent / ".cache"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    meta = load_metadata_and_labels(root)
    splits = meta["split"].values
    y = meta["Disease_Risk"].values.astype(int)
    tr, va, te = splits == "train", splits == "val", splits == "test"

    _, rgb_emb, cv_feats, cams = load_variant_arrays(root, "v2_maskpad_high", "high")
    cam_cats = sorted(np.unique(cams))
    cam_ids = np.array([cam_cats.index(c) for c in cams])

    cached = torch.load(cache_dir / "screening_step3_preds.pt", weights_only=False)

    print("Re-running S4_dann_ft (all 3 cameras, SEED=42, camera_aug=True, adv_weight=0.1)...", flush=True)
    probs4, embs4, state4 = train_and_save_s4(
        rgb_emb, y, cam_ids, tr, va, device, camera_aug=True, adv_weight=0.1
    )

    # Compare S4_dann_ft val & test AUROC vs cached
    val_auc_new = float(roc_auc_score(y[va], probs4[va]))
    test_auc_new = float(roc_auc_score(y[te], probs4[te]))
    val_auc_old = float(roc_auc_score(y[va], cached["S4_dann_ft"]["s_va"]))
    test_auc_old = float(roc_auc_score(y[te], cached["S4_dann_ft"]["s_te"]))
    thr4_new, _, _ = find_threshold_for_sensitivity(y[va], probs4[va], 0.95)

    # Build S4_dann_qe (all 3 cameras, locked C=0.003)
    df_cv = pd.DataFrame(cv_feats, columns=CV_FEATURE_NAMES)
    Q_raw = df_cv[QUAL_COLS].values.astype(np.float64)
    Q_imp = impute_from_fit(Q_raw, tr)
    q_med = np.nanmedian(Q_raw[tr], axis=0)
    q_scaler = StandardScaler().fit(Q_imp[tr])
    Q_sc = q_scaler.transform(Q_imp)

    e4_scaler = StandardScaler().fit(embs4[tr])
    E4_sc = e4_scaler.transform(embs4)
    e4_pca = PCA(64, random_state=SEED).fit(E4_sc[tr])
    E4_pca = e4_pca.transform(E4_sc)
    X4_qe = np.hstack([Q_sc, E4_pca])
    lr4 = LogisticRegression(C=0.003, max_iter=3000, class_weight="balanced", random_state=SEED).fit(X4_qe[tr], y[tr])
    sv4_q, st4_q = lr4.predict_proba(X4_qe[va])[:, 1], lr4.predict_proba(X4_qe[te])[:, 1]
    val_qe_new = float(roc_auc_score(y[va], sv4_q))
    test_qe_new = float(roc_auc_score(y[te], st4_q))
    val_qe_old = float(roc_auc_score(y[va], cached["S4_dann_qe"]["s_va"]))
    test_qe_old = float(roc_auc_score(y[te], cached["S4_dann_qe"]["s_te"]))
    thr4q_new, _, _ = find_threshold_for_sensitivity(y[va], sv4_q, 0.95)

    report = {
        "S4_dann_ft": {
            "val_auroc_cached": val_auc_old, "val_auroc_rerun": val_auc_new,
            "val_diff": val_auc_new - val_auc_old,
            "test_auroc_cached": test_auc_old, "test_auroc_rerun": test_auc_new,
            "test_diff": test_auc_new - test_auc_old,
            "thr_cached": float(cached["S4_dann_ft"]["thr"]), "thr_rerun": float(thr4_new),
            "max_abs_pred_diff_test": float(np.max(np.abs(probs4[te] - cached["S4_dann_ft"]["s_te"]))),
        },
        "S4_dann_qe_all3cams": {
            "val_auroc_cached": val_qe_old, "val_auroc_rerun": val_qe_new,
            "val_diff": val_qe_new - val_qe_old,
            "test_auroc_cached": test_qe_old, "test_auroc_rerun": test_qe_new,
            "test_diff": test_qe_new - test_qe_old,
            "thr_cached": float(cached["S4_dann_qe"]["thr"]), "thr_rerun": float(thr4q_new),
            "max_abs_pred_diff_test": float(np.max(np.abs(st4_q - cached["S4_dann_qe"]["s_te"]))),
        },
    }
    print(json.dumps(report, indent=2), flush=True)

    # Save checkpoint bundle locally in .cache (never committed)
    torch.save({
        "state_dict": state4,
        "n_cams": len(cam_cats),
        "cam_cats": cam_cats,
        "q_med": q_med,
        "q_scaler": q_scaler,
        "e4_scaler": e4_scaler,
        "e4_pca": e4_pca,
        "lr_qe": lr4,
        "rfmid_s4_ft_probs_va": probs4[va],
        "rfmid_s4_ft_probs_te": probs4[te],
        "rfmid_s4_ft_thr": float(thr4_new),
        "rfmid_s4_qe_probs_va": sv4_q,
        "rfmid_s4_qe_probs_te": st4_q,
        "rfmid_s4_qe_thr": float(thr4q_new),
        "verification": report,
    }, cache_dir / "s4_dann_all3cams_bundle.pt")

    ok = (
        abs(report["S4_dann_ft"]["val_diff"]) <= 0.002
        and abs(report["S4_dann_ft"]["test_diff"]) <= 0.002
        and abs(report["S4_dann_qe_all3cams"]["val_diff"]) <= 0.002
        and abs(report["S4_dann_qe_all3cams"]["test_diff"]) <= 0.002
    )
    print("MATCH_WITHIN_0.002:", ok, flush=True)
    if not ok:
        sys.exit(2)


if __name__ == "__main__":
    main()
