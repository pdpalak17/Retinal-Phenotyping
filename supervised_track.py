#!/usr/bin/env python3
"""Supervised screening track + shortcut audit for RFMiD (companion to the unsupervised V2/V3 pipeline).

LABELS ARE USED FOR TRAINING HERE. This is the supervised arm of the paper, kept separate from the
unsupervised arm. Protocol:
  * models fitted on the official TRAIN split only;
  * hyperparameters and decision thresholds chosen on VAL only;
  * TEST touched once, at the end, for reporting.

Feature sets (the shortcut ladder):
  camera   one-hot camera identity
  quality  20 hand-crafted biomarker/colour features (from rfmid_predictions_v2.csv)
  emb      MobileNetV2 1280-d embeddings (optional, --emb)
  quality+emb, camera+quality+emb

Outputs (in --out): shortcut_ladder.csv, per_camera.csv, camera_heldout.csv, per_disease.csv,
                    thresholded_metrics.csv, summary.json, fig_ladder.png

Usage:
  python supervised_track.py --pred rfmid_predictions_v2.csv --emb mobilenetv2_embs.npy --out sup_out
  (omit --emb to run the biomarker/camera rungs only)
"""
import argparse, json, os
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

QUAL = ['laplacian_var', 'sobel_energy', 'tophat_mean', 'tophat_p99', 'blackhat_mean', 'blackhat_p99',
        'clahe_std', 'dark_frac', 'fov_coverage', 'lab_l_mean', 'lab_a_mean', 'lab_b_mean',
        'r_mean', 'g_mean', 'b_mean', 'r_std', 'g_std', 'b_std', 'red_green_ratio', 'yellow_index']
RNG = np.random.default_rng(0)


def auc_ci(y, s, nb=1000):
    y = np.asarray(y); s = np.asarray(s)
    if y.sum() < 3 or (1 - y).sum() < 3: return np.nan, np.nan, np.nan
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    bs = []
    for _ in range(nb):
        i = np.r_[RNG.choice(pos, len(pos)), RNG.choice(neg, len(neg))]
        bs.append(roc_auc_score(y[i], s[i]))
    return roc_auc_score(y, s), *np.percentile(bs, [2.5, 97.5])


def harmonize(X, cams, fit_mask, tau=30):
    """per-camera mean/std matching with shrinkage toward global stats, fitted on `fit_mask` rows only."""
    X = X.copy(); mu_g, sd_g = X[fit_mask].mean(0), X[fit_mask].std(0) + 1e-6
    for c in np.unique(cams):
        m = cams == c; f = m & fit_mask; n = f.sum(); w = n / (n + tau)
        mu = w * X[f].mean(0) + (1 - w) * mu_g if n else mu_g
        sd = w * (X[f].std(0) + 1e-6) + (1 - w) * sd_g if n else sd_g
        X[m] = (X[m] - mu) / sd * sd_g + mu_g
    return X


def make_model(kind, C=1.0):
    if kind == 'lr': return LogisticRegression(C=C, max_iter=3000, class_weight='balanced')
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.06, max_iter=200, l2_regularization=1.0,
                                          class_weight='balanced', random_state=0)


def fit_select(Xtr, ytr, Xva, yva, kind):
    """choose C (LR) on VAL; GBM uses fixed shallow settings."""
    if kind == 'gbm': return make_model('gbm').fit(Xtr, ytr)
    best, bm = -1, None
    for C in [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]:
        m = make_model('lr', C).fit(Xtr, ytr); a = roc_auc_score(yva, m.predict_proba(Xva)[:, 1])
        if a > best: best, bm = a, m
    return bm


def build_features(p, emb, harm, pca_dim, pathology=None, artefacts=None):
    tr = (p.split == 'train').values; cams = p.camera.values
    feats = {}
    feats['camera'] = pd.get_dummies(p.camera).astype(float).values
    Q = p[QUAL].fillna(p[QUAL].median()).values.astype(float)
    if harm: Q = harmonize(Q, cams, tr)
    Q = StandardScaler().fit(Q[tr]).transform(Q); feats['quality'] = Q
    if pathology is not None:
        P = StandardScaler().fit(pathology[tr]).transform(pathology)
        feats['pathology_candidates'] = P
        feats['quality+pathology'] = np.c_[Q, P]
    if artefacts is not None:
        A = StandardScaler().fit(artefacts[tr]).transform(artefacts)
        feats['artefact_scores'] = A
        feats['quality+artefacts'] = np.c_[Q, A]
    if emb is not None:
        E = emb.astype(float)
        if harm: E = harmonize(E, cams, tr)
        E = StandardScaler().fit(E[tr]).transform(E)
        if pca_dim: E = PCA(pca_dim, random_state=0).fit(E[tr]).transform(E)
        feats['emb'] = E; feats['quality+emb'] = np.c_[Q, E]; feats['camera+quality+emb'] = np.c_[feats['camera'], Q, E]
        if pathology is not None:
            feats['emb+pathology'] = np.c_[E, P]
            feats['quality+emb+pathology'] = np.c_[Q, E, P]
            feats['camera+quality+emb+pathology'] = np.c_[feats['camera'], Q, E, P]
        if artefacts is not None:
            feats['emb+artefacts'] = np.c_[E, A]
            feats['quality+emb+artefacts'] = np.c_[Q, E, A]
            if pathology is not None:
                feats['pathology+artefacts'] = np.c_[P, A]
                feats['quality+emb+pathology+artefacts'] = np.c_[Q, E, P, A]
    if pathology is not None:
        feats['camera+quality+pathology'] = np.c_[feats['camera'], Q, P]
    if artefacts is not None:
        feats['camera+quality+artefacts'] = np.c_[feats['camera'], Q, A]
    feats['camera+quality'] = np.c_[feats['camera'], Q]
    return feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', required=True); ap.add_argument('--emb', default=None)
    ap.add_argument('--pathology_features', default=None,
                    help='optional label-free candidate feature CSV aligned by split and image_id')
    ap.add_argument('--artefact_features', default=None,
                    help='optional label-free artefact score/flag CSV aligned by split and image_id')
    ap.add_argument('--out', default='sup_out'); ap.add_argument('--harmonize', action='store_true',
                    help='per-camera feature standardisation (a shortcut-mitigation variant)')
    ap.add_argument('--pca_dim', type=int, default=64, help='PCA dims for embeddings (0 = raw)')
    ap.add_argument('--min_pos_train', type=int, default=15)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    p = pd.read_csv(a.pred).reset_index(drop=True)
    emb = np.load(a.emb) if a.emb else None
    if emb is not None: assert len(emb) == len(p), 'embedding rows must match predictions CSV row order (manifest order)'
    pathology = None
    if a.pathology_features:
        ext = pd.read_csv(a.pathology_features)
        assert len(ext) == len(p) and np.array_equal(ext.image_id.values, p.image_id.values) and np.array_equal(ext.split.values, p.split.values), \
            'pathology feature rows must match prediction image_id/split order'
        pathology = ext.drop(columns=['image_id', 'split']).fillna(0).values.astype(float)
    artefacts = None
    if a.artefact_features:
        ext = pd.read_csv(a.artefact_features)
        assert len(ext) == len(p) and np.array_equal(ext.image_id.values, p.image_id.values) and np.array_equal(ext.split.values, p.split.values), \
            'artefact feature rows must match prediction image_id/split order'
        artefacts = ext.drop(columns=['image_id', 'split']).fillna(0).values.astype(float)
    F = build_features(p, emb, a.harmonize, a.pca_dim, pathology, artefacts)
    sp = p.split.values; tr, va, te = sp == 'train', sp == 'val', sp == 'test'
    y = p.lbl_Disease_Risk.values; cams = p.camera.values
    out = {'harmonize': a.harmonize, 'n': {k: int(v.sum()) for k, v in zip(['train', 'val', 'test'], [tr, va, te])}}

    # ---- 1. shortcut ladder on Disease_Risk (train->test), LR and GBM ----
    rows, scores = [], {}
    for name, X in F.items():
        for kind in ['lr', 'gbm']:
            m = fit_select(X[tr], y[tr], X[va], y[va], kind)
            s_va, s_te = m.predict_proba(X[va])[:, 1], m.predict_proba(X[te])[:, 1]
            A, lo, hi = auc_ci(y[te], s_te)
            rows.append(dict(features=name, model=kind, val_auroc=roc_auc_score(y[va], s_va), test_auroc=A, lo=lo, hi=hi,
                             test_ap=average_precision_score(y[te], s_te)))
            scores[(name, kind)] = (m, s_te)
    lad = pd.DataFrame(rows); lad.to_csv(f'{a.out}/shortcut_ladder.csv', index=False); print(lad.round(3).to_string(index=False))

    # best model chosen on VAL only
    best = lad.sort_values('val_auroc', ascending=False).iloc[0]; bkey = (best.features, best.model)
    out['best_by_val'] = dict(features=best.features, model=best.model, val_auroc=float(best.val_auroc), test_auroc=float(best.test_auroc),
                              ci=[float(best.lo), float(best.hi)])
    m_b, s_b = scores[bkey]

    # ---- 2. per-camera test AUROC of every rung (is the score just the camera?) ----
    pc = []
    for (name, kind), (m, s) in scores.items():
        for c in np.unique(cams[te]):
            mk = cams[te] == c
            A, lo, hi = auc_ci(y[te][mk], s[mk], 500)
            pc.append(dict(features=name, model=kind, camera=c, n=int(mk.sum()), prevalence=float(y[te][mk].mean()), auroc=A, lo=lo, hi=hi))
    pd.DataFrame(pc).to_csv(f'{a.out}/per_camera.csv', index=False)
    # camera-stratified AUROC for best model (weighted by pos*neg pairs)
    w, v = [], []
    for c in np.unique(cams[te]):
        mk = cams[te] == c; yy = y[te][mk]
        if yy.min() == yy.max(): continue
        w.append(yy.sum() * (1 - yy).sum()); v.append(roc_auc_score(yy, s_b[mk]))
    out['best_camera_stratified_test_auroc'] = float(np.average(v, weights=w))

    # ---- 3. leave-one-camera-out generalisation without official-test leakage ----
    lo_rows = []
    split_names = p.split.values
    for held in np.unique(cams):
        # Fit only on official TRAIN images from the other cameras and evaluate
        # only on official TEST images from the held camera. Validation and test
        # labels from the non-held cameras never enter this fold's training.
        trm = (split_names == 'train') & (cams != held)
        tem = (split_names == 'test') & (cams == held)
        if y[tem].min() == y[tem].max(): continue
        held_features = ['quality', 'emb', 'quality+emb'] if emb is not None else ['quality']
        if pathology is not None:
            held_features += ['pathology_candidates', 'quality+pathology']
            if emb is not None: held_features += ['emb+pathology', 'quality+emb+pathology']
        if artefacts is not None:
            held_features += ['artefact_scores', 'quality+artefacts']
            if emb is not None: held_features += ['emb+artefacts', 'quality+emb+artefacts']
            if pathology is not None and emb is not None: held_features += ['pathology+artefacts', 'quality+emb+pathology+artefacts']
        for name in held_features:
            X = F[name]; m = make_model('lr', 0.1).fit(X[trm], y[trm])
            A, lo, hi = auc_ci(y[tem], m.predict_proba(X[tem])[:, 1], 500)
            lo_rows.append(dict(held_out_camera=held, n=int(tem.sum()), features=name, auroc=A, lo=lo, hi=hi))
    pd.DataFrame(lo_rows).to_csv(f'{a.out}/camera_heldout.csv', index=False); print(pd.DataFrame(lo_rows).round(3).to_string(index=False))

    # ---- 4. per-disease (multi-label one-vs-rest) with the best feature set, LR ----
    feat_name = best.features if best.features != 'camera' else 'camera+quality'
    X = F[feat_name]; dis = [c for c in p.columns if c.startswith('lbl_') and c != 'lbl_Disease_Risk']
    pdz, thr_rows = [], []
    for l in dis:
        yd = p[l].values
        if yd[tr].sum() < a.min_pos_train or yd[te].sum() < 5: continue
        m = fit_select(X[tr], yd[tr], X[va], yd[va], 'lr') if yd[va].sum() >= 3 else make_model('lr', 0.1).fit(X[tr], yd[tr])
        s_va, s_te = m.predict_proba(X[va])[:, 1], m.predict_proba(X[te])[:, 1]
        A, lo, hi = auc_ci(yd[te], s_te, 500)
        # threshold maximising F1 on VAL, applied to TEST
        ths = np.quantile(s_va, np.linspace(.5, .99, 50)); f1v = [f1_score(yd[va], s_va >= t, zero_division=0) for t in ths]
        t = ths[int(np.argmax(f1v))]
        pdz.append(dict(disease=l[4:], n_train_pos=int(yd[tr].sum()), n_test_pos=int(yd[te].sum()), test_auroc=A, lo=lo, hi=hi,
                        test_ap=average_precision_score(yd[te], s_te), test_prevalence=float(yd[te].mean()),
                        f1_at_val_threshold=f1_score(yd[te], s_te >= t, zero_division=0)))
    pdz = pd.DataFrame(pdz).sort_values('test_auroc', ascending=False); pdz.to_csv(f'{a.out}/per_disease.csv', index=False)
    out['per_disease_macro_auroc'] = float(pdz.test_auroc.mean()); out['per_disease_macro_ap'] = float(pdz.test_ap.mean())
    out['per_disease_features'] = feat_name

    # ---- 5. thresholded screening metrics, threshold chosen on VAL (Youden / fixed sensitivity 0.90) ----
    s_vb = scores[bkey][0].predict_proba(F[bkey[0]][va])[:, 1]; rows = []
    for tag in ['youden', 'sens90']:
        ths = np.unique(s_vb); best_t = None
        if tag == 'youden':
            j = [((s_vb >= t) & (y[va] == 1)).sum() / y[va].sum() + ((s_vb < t) & (y[va] == 0)).sum() / (1 - y[va]).sum() - 1 for t in ths]
            best_t = ths[int(np.argmax(j))]
        else:
            ok = [t for t in ths if ((s_vb >= t) & (y[va] == 1)).sum() / y[va].sum() >= .90]; best_t = max(ok) if ok else ths.min()
        pr = s_b >= best_t; yt = y[te]
        tp, fn = ((pr) & (yt == 1)).sum(), ((~pr) & (yt == 1)).sum(); tn, fp = ((~pr) & (yt == 0)).sum(), ((pr) & (yt == 0)).sum()
        rows.append(dict(rule=tag, threshold=float(best_t), sensitivity=tp / (tp + fn), specificity=tn / (tn + fp), precision=tp / max(tp + fp, 1),
                         accuracy=(tp + tn) / len(yt), balanced_accuracy=.5 * (tp / (tp + fn) + tn / (tn + fp)), f1=2 * tp / (2 * tp + fp + fn)))
    pd.DataFrame(rows).to_csv(f'{a.out}/thresholded_metrics.csv', index=False); print(pd.DataFrame(rows).round(3).to_string(index=False))

    json.dump(out, open(f'{a.out}/summary.json', 'w'), indent=1, default=float); print(json.dumps(out, indent=1, default=float))

    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    g = lad[lad.model == 'lr'].sort_values('test_auroc'); fig, ax = plt.subplots(figsize=(6.5, 3.2)); y_ = np.arange(len(g))
    ax.errorbar(g.test_auroc, y_, xerr=[g.test_auroc - g.lo, g.hi - g.test_auroc], fmt='o', color='#2a6fb0'); ax.axvline(.5, ls='--', color='grey')
    ax.set_yticks(y_); ax.set_yticklabels(g.features); ax.set_xlabel('Test AUROC, Disease_Risk (logistic regression)')
    for s in ['top', 'right']: ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(f'{a.out}/fig_ladder.png', dpi=200)


if __name__ == '__main__':
    main()
