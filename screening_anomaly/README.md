# Screening & Normal-Only Anomaly Detection (`screening_anomaly/`)

## Aim

Leak-free evaluation and iterative ablation study for two tasks on the **Retinal Fundus Multi-Disease Image Dataset (RFMiD)**, isolated from clustering and multi-disease classification:
1. **Supervised Binary Screening (`Disease_Risk`)**, evaluating cross-camera generalization via split-safe Leave-One-Camera-Out (LOCO) validation on RFMiD and external generalization on Messidor-2 and ODIR-5K.
2. **Normal-Only Anomaly Detection**, where every model, scaler, PCA, colour gain, harmonization, quality regression, and z-score reference is fitted strictly on normal training retinas (`n = 394`).

> **Research Notice:** All results are retrospective experimental benchmarks. No clinical-use claims are made.

---

## Datasets, Official Links & Access Terms

### 1. RFMiD (Internal Training, Validation & Test)
- **Official Dataset Page:** [IEEE DataPort — Retinal Fundus Multi-Disease Image Dataset (RFMiD)](https://ieee-dataport.org/open-access/retinal-fundus-multi-disease-image-dataset-rfmid) (DOI: [`10.21227/s3g7-st65`](https://dx.doi.org/10.21227/s3g7-st65))
- **Access Terms:** Open Access on IEEE DataPort (free download for registered IEEE DataPort users; users must obtain the dataset directly from IEEE DataPort).
- **Dataset License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**) for the RFMiD dataset (see `../LICENSE.txt`).
- **Splits (`3,170` MD5-deduplicated images):** Train `1,905` (`394` normal / `1,511` diseased, `79.3%`), Validation `634` (`132` normal / `502` diseased, `79.2%`), Test `631` (`127` normal / `504` diseased, `79.9%`).
- **Per-camera test breakdown:** `2048×1536` (`n = 64`, `19` pos / `45` neg, `29.7%`), `2144×1424` (`n = 439`, `407` pos / `32` neg, `92.7%`), `4288×2848` (`n = 128`, `78` pos / `50` neg, `60.9%`).

RFMiD data was obtained from IEEE DataPort: https://ieee-dataport.org/open-access/retinal-fundus-multi-disease-image-dataset-rfmid
The dataset is not included in this repository; please download it from the official page.

### 2. Messidor-2 (External Test-Only Validation)
- **Official Image Source & Terms:** [ADCIS — Messidor-2](https://www.adcis.net/en/third-party/messidor2/) (`1,748` macula-centered fundus images across `874` patient pairs in `messidor-2.csv`; resolutions `2240×1488`: `616`, `2304×1536`: `604`, `1440×960`: `528`). Distributed by ADCIS under a non-commercial academic EULA prohibiting image redistribution.
- **Adjudicated Grades Source:** [`google-brain/messidor2-dr-grades`](https://www.kaggle.com/datasets/google-brain/messidor2-dr-grades) (`messidor_data.csv`, Krause et al. *Ophthalmology* 2018).
- **Matching & Audit:** `0` MD5 overlap with RFMiD; `0` unmatched images or CSV rows (case-insensitive filename match); `4` ungradable images (`adjudicated_gradable = 0`, missing `adjudicated_dr_grade`) excluded, leaving **`1,744` evaluable images across `874` patients** (DR grades: `0`: `1,017`, `1`: `270`, `2`: `347`, `3`: `75`, `4`: `35`).
- **Target Scope:** Primary = referable DR (`grade >= 2`, `457/1,744 = 26.2%`); Secondary = any DR (`grade >= 1`, `727/1,744 = 41.7%`). Because Messidor-2 grades DR only whereas RFMiD flags 46 ocular diseases, Messidor-2 "negative" eyes may harbor non-DR retinal pathologies.

### 3. ODIR-5K / OIA-ODIR (External Test-Only Validation, Training Split Only)
- **Official Challenge & Mirrors:** [ODIR-2019 Grand Challenge](https://odir2019.grand-challenge.org/dataset/), [GitHub (`nkicsl/OIA-ODIR`)](https://github.com/nkicsl/OIA-ODIR), and [Academic Torrents Mirror (`cf3b8d5ecdd4284eb9b3a80fcfe9b1d621548f72`)](https://academictorrents.com/details/cf3b8d5ecdd4284eb9b3a80fcfe9b1d621548f72). Uses the `3,500`-patient training images and `ODIR-5K_Training_Annotations(Updated)_V2.xlsx` (identical across all `3,500` rows to `training annotation (English).xlsx`); challenge test images lack public labels. No explicit dataset license is stated in the source repository or challenge page.
- **Matching, Audit & Fixed Label Rule (`prepare_odir_labels.py`):** `0` MD5 overlap with RFMiD; `0` duplicate MD5s in ODIR; `0` missing images or rows. Fixed before any model scoring on ODIR: `abnormal = 1` for any non-quality finding keyword (`3,875` eyes), `abnormal = 0` for `'normal fundus'` without findings (`3,095` eyes), and `30` quality-only/non-fundus eyes excluded (`lens dust`, `low image quality`, `optic disk photographically invisible`, `image offset`, `no fundus image`, `anterior segment image`), leaving **`6,970` evaluable eyes across `3,499` patients** (`55.6%` abnormal prevalence; `102` keyword counts in [results/odir_keyword_counts.csv](results/odir_keyword_counts.csv)).
- **Target Scope:** Primary = any abnormal eye (matching RFMiD `Disease_Risk`). Secondary = DR eyes vs. normal eyes (`dr_eye = 1` for non-hypertensive, non-chorio, non-myopic `'retinopathy'` keywords; other diseases dropped -> `4,896` eyes across `2,830` patients, `1,801` DR / `3,095` normal, `36.8%` prevalence). Because ODIR-5K's DR set includes `552` mild nonproliferative DR eyes, it is closer to Messidor-2's **any DR (`>= 1`)** than to **referable DR (`>= 2`)**.

---

## Method

### Baseline Corrections (`run_baseline_e0_e5.py`)
1. **Normal-Only Anomaly Pipeline**: Fixes the original defect where anomaly models were trained on all `1,905` images (`79.3%` diseased). All preprocessing, `ConvRetinalAE`, `HybridFeatureAE`, `PCA`, `IsolationForest`, `NearestNeighbors`, per-camera robust z-scores, and `Ridge` quality residualization fit exclusively on `split == 'train' & Disease_Risk == 0` (`n = 394`); early stopping uses normal validation (`n = 132`).
2. **Leak-Free Screening & LOCO**: Imputation medians fit on `train` only. In LOCO, imputation, scaling, PCA, harmonization, hyperparameter tuning (`C`, `lambda`), and threshold selection fit strictly on `train`/`val` images from the two non-held cameras.
3. **Operating Point**: Decision thresholds are fixed on RFMiD `val` for `95%` target sensitivity (`n_boot = 1,000` for metric CIs, `2,000` for paired AUROC differences; patient-clustered on Messidor-2 via `messidor-2.csv` and on ODIR-5K via `patient_id`).

### Step 3 Ablations & External Inference
- **Screening (`v2_maskpad_high` / E5, `SEED = 42`)**: `S0_frozen_qe`, `S0b_frozen_emb`, `S1_harmonized_qe`, `S2_partial_ft`/`qe`, `S3_camera_aug_ft`/`qe`, and `S4_dann_ft`/`qe`. For external validation (`run_external_messidor2.py`, `run_external_odir.py`), `S4_dann_qe_all3cams` denotes the `S4_dann_qe` model fitted on all 3 RFMiD cameras with locked settings (`lam = 0.1, C = 0.003`), verified to match cached RFMiD `val`/`test` predictions (`0.0` AUROC diff).
- **Anomaly (`v2_maskpad_high`, normal-train-only, `SEED = 42`)**: Compares kNN (global vs. per-camera norm), Ledoit-Wolf Mahalanobis, and PatchCore (`n_coreset = 4,096`) across ImageNet MobileNetV2 (`A1`–`A3`) and retina-specific `ClementP/FundusDRGrading-vit_small_patch14_dinov2` (`A4a`–`A5`, zero RFMiD/Messidor-2/ODIR-5K overlap). `FLAIR-ResNet50` (`A6a`–`A6b`) overlaps both RFMiD (`04_RFMid`) and Messidor (`02_MESIDOR`) pretraining and is excluded from selection/external scoring.

---

## Setup & Reproduction

```bash
pip install numpy pandas scipy scikit-learn matplotlib opencv-python torch torchvision huggingface_hub safetensors kagglehub openpyxl
```

Run from the repository root:
```bash
python screening_anomaly/run_baseline_e0_e5.py --root . --out screening_anomaly/results
python screening_anomaly/run_screening_step3.py --root . --out screening_anomaly/results --phase select
python screening_anomaly/run_screening_step3.py --root . --out screening_anomaly/results --phase eval_test
python screening_anomaly/run_anomaly_step3.py --root . --out screening_anomaly/results --phase select
python screening_anomaly/run_anomaly_step3.py --root . --out screening_anomaly/results --phase eval_test
python screening_anomaly/save_and_verify_checkpoints.py --root .
python screening_anomaly/evaluate_diagnostics.py --root . --out screening_anomaly/results --figures screening_anomaly/figures
python screening_anomaly/run_external_messidor2.py --root . --val_dir "Validation Data" --out screening_anomaly/results
python screening_anomaly/prepare_odir_labels.py --xlsx "ODIR\ODIR-5K_Training_Annotations(Updated)_V2.xlsx" --img_dir "ODIR\images"
python screening_anomaly/run_external_odir.py --odir_img_dir "ODIR\images"
python screening_anomaly/make_figures.py --root . --val_dir "Validation Data" --figures screening_anomaly/figures
```

---

## Internal Results (RFMiD Official Test Split, n = 631; Image-Level CIs)

### 1. Corrected E0–E5 Baselines (Normal-Only Anomaly & Leak-Free Screening/LOCO)

| Variant | Old Raw AUROC | Corrected Raw AUROC [95% CI] | Old Q-Adj AUROC | Corrected Q-Adj AUROC [95% CI] | Q-Adj AP [95% CI] | Q-Adj Sens / Spec | Screening Test AUROC [95% CI] | LOCO Mean AUROC (`q+e`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **E0** | 0.6183 | 0.8426 [0.8061, 0.8763] | 0.6930 | 0.8184 [0.7754, 0.8576] | 0.9405 [0.9222, 0.9569] | 0.9702 / 0.3307 | 0.9591 [0.9433, 0.9727] | 0.8746 |
| **E1** | 0.6360 | 0.8305 [0.7911, 0.8653] | 0.6664 | 0.8099 [0.7670, 0.8476] | 0.9389 [0.9215, 0.9541] | 0.9663 / 0.2677 | 0.9570 [0.9404, 0.9715] | 0.8777 |
| **E2** | 0.7235 | **0.8861** [0.8549, 0.9137] | 0.6543 | **0.8743** [0.8425, 0.9046] | **0.9643** [0.9532, 0.9743] | 0.9643 / 0.3543 | 0.9601 [0.9440, 0.9741] | 0.8839 |
| **E3** | 0.6443 | 0.8304 [0.7918, 0.8648] | 0.6617 | 0.8022 [0.7596, 0.8402] | 0.9366 [0.9196, 0.9520] | 0.9663 / 0.2913 | 0.9568 [0.9400, 0.9715] | 0.8758 |
| **E4** | 0.7161 | 0.8811 [0.8489, 0.9100] | 0.6562 | 0.8670 [0.8328, 0.8996] | 0.9613 [0.9491, 0.9723] | 0.9683 / 0.3228 | **0.9604** [0.9444, 0.9742] | **0.8874** |
| **E5** | 0.7058 | 0.8743 [0.8394, 0.9065] | 0.6581 | 0.8511 [0.8114, 0.8886] | 0.9531 [0.9361, 0.9670] | 0.9603 / **0.3622** | 0.9596 [0.9424, 0.9744] | 0.8685 |

### 2. Step 3 Screening & LOCO Ablations (`screening_step3_test.csv`, `screening_step3_loco_mean.csv`)

| Run | Val AUROC | Test AUROC [95% CI] | Test AP [95% CI] | Test Sens / Spec | LOCO Mean AUROC | LOCO Mean Sens / Spec |
|---|---:|---:|---:|---:|---:|---:|
| `S0_frozen_qe` | 0.9424 | 0.9593 [0.9423, 0.9740] | 0.9891 [0.9843, 0.9935] | 0.9524 / **0.7874** | 0.8685 | 0.7716 / 0.5711 |
| `S0b_frozen_emb` | 0.9419 | 0.9572 [0.9397, 0.9728] | 0.9887 [0.9836, 0.9931] | 0.9524 / **0.7874** | 0.8534 | 0.8229 / 0.4386 |
| `S1_harmonized_qe` | 0.9377 | 0.9406 [0.9189, 0.9601] | 0.9833 [0.9763, 0.9896] | 0.9484 / 0.6772 | 0.8769 | 0.5022 / **0.6653** |
| `S2_partial_ft` | 0.9401 | 0.9678 [0.9540, 0.9802] | **0.9919** [0.9885, 0.9952] | 0.9524 / 0.7795 | 0.8681 | 0.8396 / 0.4966 |
| `S2_partial_qe` | 0.9363 | 0.9647 [0.9480, 0.9785] | 0.9910 [0.9866, 0.9948] | 0.9563 / 0.7717 | 0.8552 | 0.9106 / 0.3795 |
| `S3_camera_aug_ft` | 0.9432 | 0.9657 [0.9515, 0.9793] | 0.9914 [0.9878, 0.9949] | 0.9603 / 0.7559 | 0.8979 | 0.8588 / 0.4290 |
| `S3_camera_aug_qe` | 0.9424 | 0.9632 [0.9481, 0.9771] | 0.9907 [0.9867, 0.9944] | 0.9544 / 0.7559 | 0.8745 | **0.9298** / 0.3268 |
| **`S4_dann_ft` ★ (Screening sel.)** | **0.9492** | **0.9681** [0.9540, 0.9810] | **0.9919** [0.9878, 0.9952] | **0.9663** / 0.7402 | 0.8535 | 0.8419 / 0.4573 |
| **`S4_dann_qe` ★ (LOCO sel.)** | 0.9345 | 0.9647 [0.9490, 0.9787] | 0.9908 [0.9860, 0.9947] | 0.9563 / 0.7480 | **0.8994** | 0.8505 / 0.4957 |

### 3. Internal Paired AUROC Differences, Confusion Matrices, PPV/NPV & Calibration

- **Paired AUROC differences (`paired_auroc_diff_ci.csv`, `n_boot = 2,000`)**:
  - `S4_dann_ft - S0_frozen_qe` (`all_test`): `+0.0088` (`[-0.0021, +0.0197]`, `p = 0.121`); `2048×1536` `+0.0012` (`p = 0.998`), `2144×1424` `+0.0394` (`[+0.0172, +0.0646]`, `p < 0.001`), `4288×2848` `-0.0059` (`p = 0.575`).
  - LOCO `S4_dann_qe - S0_frozen_qe` (`mean_across_3_cameras`): `+0.0309` (`[-0.0077, +0.0717]`, `p = 0.125`); held `2048×1536` `+0.0772` (`p = 0.175`), held `2144×1424` `+0.0202` (`p = 0.190`), held `4288×2848` `-0.0046` (`p = 0.709`).
- **Confusion matrices, PPV/NPV & calibration (`selected_models_confusion_ppv_npv.csv`, `selected_screening_calibration.csv`)**:
  - `S4_dann_ft` (`all_test`): `TP=487, FP=33, TN=94, FN=17`, `PPV=0.9365`, `NPV=0.8468`, `Brier=0.0807`, `ECE=0.1045`, `intercept=1.7219`, `slope=1.5258` (vs. `S0_frozen_qe`: `TP=480, FP=27, TN=100, FN=24`, `PPV=0.9467`, `NPV=0.8065`, `Brier=0.1029`, `ECE=0.1402`).
  - LOCO `S4_dann_qe`: `held_2048×1536` (`AUROC=0.8234`, `TP=11, FP=3, TN=42, FN=8`, `Sens=0.5789`, `Spec=0.9333`, `Brier=0.1692`, `ECE=0.1619`); `held_2144×1424` (`AUROC=0.9156`, `TP=401, FP=29, TN=3, FN=6`, `Sens=0.9853`, `Spec=0.0938`, `Brier=0.0718`, `ECE=0.0653`); `held_4288×2848` (`AUROC=0.9592`, `TP=77, FP=27, TN=23, FN=1`, `Sens=0.9872`, `Spec=0.4600`, `Brier=0.0834`, `ECE=0.0414`).

### 4. Step 3 Anomaly Detection Ablations (`anomaly_step3_test.csv`)

| Run | Val Q-Adj AUROC | Test Q-Adj AUROC [95% CI] | Test Q-Adj Sens / Spec | Test Raw AUROC [95% CI] | Test Raw Sens / Spec |
|---|---:|---:|---:|---:|---:|
| `A1a_mobilenet_knn_global` | 0.8452 | 0.8608 [0.8283, 0.8936] | 0.9544 / 0.3780 | 0.8868 [0.8576, 0.9172] | 0.9563 / 0.3465 |
| `A1b_mobilenet_knn_camnorm` | 0.8399 | 0.8588 [0.8240, 0.8922] | 0.9563 / **0.4016** | 0.8890 [0.8596, 0.9189] | 0.9603 / 0.3543 |
| `A2_mobilenet_mahalanobis` | 0.8455 | **0.8650** [0.8307, 0.8979] | 0.9504 / 0.3858 | **0.8910** [0.8622, 0.9202] | 0.9623 / **0.4173** |
| `A3_mobilenet_patchcore` | 0.8338 | 0.8311 [0.7937, 0.8651] | 0.9643 / 0.1654 | 0.7819 [0.7386, 0.8214] | 0.9504 / 0.1732 |
| `A4a_dinov2_retinal_knn_global` | 0.8276 | 0.8080 [0.7738, 0.8420] | 0.9345 / 0.2520 | 0.8474 [0.8167, 0.8780] | 0.9583 / 0.2362 |
| `A4b_dinov2_retinal_knn_camnorm` | 0.8202 | 0.8052 [0.7673, 0.8421] | 0.9325 / 0.2598 | 0.8456 [0.8127, 0.8784] | 0.9563 / 0.2835 |
| `A4c_dinov2_retinal_mahalanobis` | 0.8393 | 0.8291 [0.7951, 0.8633] | 0.9603 / 0.2205 | 0.8595 [0.8275, 0.8903] | 0.9702 / 0.2677 |
| **`A4d_dinov2_retinal_patchcore` ★ (Val sel.)** | **0.8528** | 0.8276 [0.7947, 0.8606] | 0.9365 / 0.2441 | 0.8524 [0.8216, 0.8822] | 0.9544 / 0.3071 |
| `A5_dinov2_global_plus_patchcore` | 0.8524 | 0.8291 [0.7955, 0.8615] | 0.9405 / 0.2441 | 0.8543 [0.8236, 0.8841] | 0.9563 / 0.2835 |
| `A6a_flair_knn_overlap_ref` *(RFMiD overlap)* | 0.8883 | 0.8820 [0.8529, 0.9102] | 0.9504 / 0.3307 | 0.9157 [0.8931, 0.9379] | 0.9603 / 0.4567 |
| `A6b_flair_mahalanobis_overlap_ref` *(RFMiD overlap)* | 0.8976 | 0.8960 [0.8677, 0.9222] | 0.9623 / 0.3543 | 0.9149 [0.8898, 0.9390] | 0.9722 / 0.4409 |

---

## External Validation (Messidor-2 & ODIR-5K)

RFMiD-trained supervised screening models **did not generalize to either external dataset** under locked models and validation thresholds (`95%` RFMiD `val` sensitivity).

### 1. Messidor-2 (`1,744` gradable eyes / `874` patients; `4` ungradable excluded, `0` RFMiD MD5 overlap; patient-cluster 95% CIs)
- **Primary target — Referable DR (`grade >= 2`, prevalence `26.2%`)**: Referable-DR AUROC ranged from **`0.6240–0.6744`** for supervised screening (`S0_frozen_qe`: `0.6240` `[0.5859, 0.6629]`; `S4_dann_ft`: `0.6561` `[0.6170, 0.6927]`; `S4_dann_qe_all3cams`: `0.6744` `[0.6372, 0.7113]`) and **`0.8157–0.8311`** for `A4d` PatchCore anomaly detection (`0.8157` Raw; `0.8311` Q-Adj with `0.1204` specificity).
- **Secondary target — Any DR (`grade >= 1`, prevalence `41.7%`)**: Screening AUROC was `0.5664–0.6003`, and `A4d` PatchCore reached `0.7129` (Raw) / `0.7355` (Q-Adj).
- **Saved Messidor-2 outputs**: [results/external_messidor2_results.csv](results/external_messidor2_results.csv), [results/external_messidor2_paired_diff_ci.csv](results/external_messidor2_paired_diff_ci.csv), and [results/external_messidor2_audit.json](results/external_messidor2_audit.json).

### 2. ODIR-5K (`6,970` evaluable eyes / `3,499` patients; `30` quality-only excluded, `0` RFMiD MD5 overlap; patient-cluster 95% CIs)
- **Primary target — Any Abnormal Eye (`3,875` pos / `3,095` neg, prevalence `55.6%`)**: Screening AUROC ranged from **`0.6521–0.6793`** (`S0_frozen_qe`: `0.6521` `[0.6390, 0.6661]`, `Sens 0.8637`, `Spec 0.2588`, `Brier 0.2718`, `ECE 0.1845`; `S4_dann_ft`: `0.6742` `[0.6611, 0.6881]`, `Sens 0.9280`, `Spec 0.1535`, `Brier 0.2605`, `ECE 0.1749`; `S4_dann_qe_all3cams`: `0.6793` `[0.6663, 0.6928]`, `Sens 0.9045`, `Spec 0.2129`, `Brier 0.3037`, `ECE 0.2644`) and **`0.7181–0.7268`** for `A4d` PatchCore (`0.7181` Raw `[0.7054, 0.7309]`, `Sens 0.9262`, `Spec 0.1774`; `0.7268` Q-Adj `[0.7143, 0.7393]`, `Sens 0.9337`, `Spec 0.1767`). Paired diffs vs. `S0_frozen_qe`: `S4_dann_ft` `+0.0221` (`[+0.0140, +0.0306]`, `p < 0.001`), `S4_dann_qe_all3cams` `+0.0272` (`[+0.0179, +0.0366]`, `p < 0.001`).
- **Secondary target — DR vs. Normal (`4,896` eyes / `2,830` patients; `1,801` DR / `3,095` normal, prevalence `36.8%`; includes mild DR, closer to Messidor-2 `any DR >= 1`)**: Screening AUROC was **`0.5587–0.5932`** (`S0_frozen_qe`: `0.5587` `[0.5395, 0.5795]`; `S4_dann_ft`: `0.5746` `[0.5545, 0.5954]`; `S4_dann_qe_all3cams`: `0.5932` `[0.5731, 0.6140]`), while `A4d` PatchCore reached **`0.6861`** (Raw `[0.6681, 0.7052]`) / **`0.7075`** (Q-Adj `[0.6896, 0.7260]`). Paired diffs vs. `S0_frozen_qe`: `+0.0159` (`[+0.0043, +0.0263]`, `p = 0.006`) and `+0.0345` (`[+0.0214, +0.0460]`, `p < 0.001`).
- **Saved ODIR-5K outputs & supplementary figure**: [results/external_odir_results.csv](results/external_odir_results.csv), [results/external_odir_paired_diff_ci.csv](results/external_odir_paired_diff_ci.csv), [results/external_odir_by_size.csv](results/external_odir_by_size.csv), [results/external_odir_audit.json](results/external_odir_audit.json), [results/odir_keyword_counts.csv](results/odir_keyword_counts.csv), and [figures/fig_supp_external_validation.png](figures/fig_supp_external_validation.png).

---

## Limitations

1. **DANN gains are not statistically clear internally**: On RFMiD, neither `S4_dann_ft - S0_frozen_qe` (`+0.0088`, `p = 0.121`) nor LOCO `S4_dann_qe - S0_frozen_qe` (`+0.0309`, `p = 0.125`) excludes `0`.
2. **External transfer & poor threshold transfer**: RFMiD-trained screening performance did not generalize to either external dataset (Messidor-2 or ODIR-5K). Fixed RFMiD `95%`-sensitivity thresholds also fail to preserve target sensitivity/specificity across RFMiD cameras and external datasets (`Spec 0.1535–0.2588` on ODIR-5K) with miscalibrated probabilities (`slope = 0.100–0.244` on ODIR-5K).
3. **Image-level CIs on RFMiD**: RFMiD omits patient IDs and eye laterality, so patient-level split leakage cannot be audited and RFMiD CIs are image-level (unlike Messidor-2 and ODIR-5K CIs, which are patient-clustered across `874` and `3,499` patients).
4. **High RFMiD prevalence & target mismatch**: RFMiD test prevalence is `79.9%` (`92.7%` on `2144×1424`), elevating internal PPV/AP. Messidor-2 grades DR only, so Messidor-2 "negative" eyes may harbor non-DR ocular pathologies.
5. **Augmentation choice used all cameras**: In `run_screening_step3.py`, `use_aug_for_s4 = True` was chosen from full-`val` (`S3 >= S2`) before LOCO, even though `lam`, `C`, scalers, PCA, and thresholds were tuned strictly within training cameras.
6. **Validation-to-test reversal in anomaly detection**: `A4d` ranked #1 on RFMiD `val` Q-Adj (`0.8528`) but dropped to `0.8276` on RFMiD `test` (below `A2_mobilenet_mahalanobis` `0.8650`), yet generalized best externally on Messidor-2 (`0.8311` Q-Adj on referable DR), likely reflecting its DR-specific pretraining domain.

---

## Figures, Licensing & Citations

- [fig1_pipeline_overview.png](figures/fig1_pipeline_overview.png) — Study pipeline overview (RFMiD splits, preprocessing, screening/anomaly tracks, validation lock, and internal/external tests)
- [fig2_roc_pr_curves.png](figures/fig2_roc_pr_curves.png) — RFMiD Test ROC and Precision-Recall curves
- [fig3_confusion_matrices.png](figures/fig3_confusion_matrices.png) — RFMiD Test confusion matrices at locked 95%-sensitivity thresholds
- [fig4_calibration.png](figures/fig4_calibration.png) — RFMiD Test and LOCO reliability curves
- [fig5_per_camera_and_loco.png](figures/fig5_per_camera_and_loco.png) — Step 3 screening progression, per-camera test, and LOCO AUROC
- [fig7_anomaly_comparison.png](figures/fig7_anomaly_comparison.png) — All-train vs. normal-only anomaly baselines and Step 3 detector comparison
- [fig_supp_external_validation.png](figures/fig_supp_external_validation.png) — Supplementary external validation on Messidor-2 and ODIR-5K (internal vs. external AUROC, calibration, ROC/PR, and confusion matrices)

- **Code License:** Not selected (no open-source code license has been chosen yet for the scripts in this repository).
- **RFMiD Dataset License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**), applicable only to the RFMiD dataset (see `../LICENSE.txt`).
- **Messidor-2 Terms:** Distributed by ADCIS under a non-commercial academic EULA (images are not redistributed).
- **ODIR-5K / OIA-ODIR Terms:** No explicit license is stated in the source repository or challenge page (images and labels are not redistributed).

**Citations:**
- S. Pachade, P. Porwal, D. Thulkar, M. Kokare, G. Deshmukh, V. Sahasrabuddhe, L. Giancardo, and F. Meriaudeau, "Retinal Fundus Multi-Disease Image Dataset (RFMiD): A Dataset for Multi-Disease Detection Research," *Data*, vol. 6, no. 2, p. 14, 2021. DOI: [`10.3390/data6020014`](https://doi.org/10.3390/data6020014)
- S. Pachade, P. Porwal, D. Thulkar, M. Kokare, G. Deshmukh, et al., "Retinal Fundus Multi-disease Image Dataset (RFMiD)," IEEE DataPort, Nov. 25, 2020. DOI: [`10.21227/s3g7-st65`](https://dx.doi.org/10.21227/s3g7-st65)
- E. Decencière, X. Zhang, G. Cazuguel, et al., "Feedback on a publicly distributed image database: the Messidor database," *Image Analysis & Stereology*, vol. 33, no. 3, pp. 231–234, 2014. DOI: [`10.5566/ias.1155`](https://doi.org/10.5566/ias.1155)
- J. Krause, V. Gulshan, E. Rahimy, et al., "Grader variability and the importance of reference standards for evaluating machine learning models for diabetic retinopathy," *Ophthalmology*, vol. 125, no. 8, pp. 1264–1272, 2018. DOI: [`10.1016/j.ophtha.2018.01.034`](https://doi.org/10.1016/j.ophtha.2018.01.034)
- N. Li, T. Li, C. Hu, K. Wang, and H. Kang, "A Benchmark of Ocular Disease Intelligent Recognition: One Shot for Multi-disease Detection," arXiv:[`2102.07978`](https://arxiv.org/abs/2102.07978), 2021.
