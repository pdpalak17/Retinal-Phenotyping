# Retinal Screening & Normal-Only Anomaly Detection (`screening-anomaly` branch)

## Aim

This branch (`screening-anomaly`) isolates and strengthens two retinal fundus imaging tasks from the **Retinal Fundus Multi-Disease Image Dataset (RFMiD)** without clustering or multi-disease classification:

1. **Binary Retinal Disease Screening (`Disease_Risk`)**: Predicting overall retinal abnormality (`Disease_Risk = 1` vs. normal `0`), evaluating cross-camera generalization via Leave-One-Camera-Out (LOCO) validation on RFMiD and external generalization on Messidor-2 and ODIR-5K.
2. **Normal-Reference Anomaly Detection**: Fitting representation scalers, autoencoders, covariance/kNN/PatchCore models, quality regression, and reference z-scores strictly on **normal training images (`n = 394`)**, evaluated via both raw and quality-adjusted anomaly scores.

> **Research Notice:** All results are experimental benchmarks on retrospective research datasets. No clinical-use, diagnostic, or deployment claims are made.

---

## Datasets, Official Links & Access Terms

### 1. Internal Dataset: RFMiD (Retinal Fundus Multi-Disease Image Dataset)
- **Official Page & Access:** [IEEE DataPort — Retinal Fundus Multi-Disease Image Dataset (RFMiD)](https://ieee-dataport.org/open-access/retinal-fundus-multi-disease-image-dataset-rfmid) (DOI: [`10.21227/s3g7-st65`](https://dx.doi.org/10.21227/s3g7-st65)). Hosted on IEEE DataPort as Open Access (free download for registered IEEE DataPort users; users must obtain the images and label CSVs directly from IEEE DataPort).
- **Dataset License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**), covering the RFMiD dataset itself (see [LICENSE.txt](LICENSE.txt)).
- **Cohort & Cameras:** `3,170` MD5-deduplicated fundus images across official splits (`1,905` train / `634` val / `631` test) from three camera resolutions: `2144×1424` (`1,493` train / `495` val / `439` test), `4288×2848` (`275` / `92` / `128`), and `2048×1536` (`137` / `47` / `64`). Overall `Disease_Risk` prevalence is `79.3%` in train (`1,511/1,905`, `394` normal), `79.2%` in val (`502/634`, `132` normal), and `79.9%` in test (`504/631`, `127` normal).

RFMiD data was obtained from IEEE DataPort: https://ieee-dataport.org/open-access/retinal-fundus-multi-disease-image-dataset-rfmid
The dataset is not included in this repository; please download it from the official page.

### 2. External Dataset: Messidor-2 + Adjudicated DR Grades
- **Official Image Source & Terms:** [ADCIS — Messidor-2](https://www.adcis.net/en/third-party/messidor2/) (`1,748` images, `874` paired patient examinations in `messidor-2.csv`), distributed by ADCIS under a non-commercial academic End-User License Agreement prohibiting image redistribution.
- **Adjudicated Grades Source:** [`google-brain/messidor2-dr-grades`](https://www.kaggle.com/datasets/google-brain/messidor2-dr-grades) (`messidor_data.csv`, Krause et al., *Ophthalmology* 2018).
- **Overlap & Completeness:** `0` MD5 overlap with RFMiD; `0` unmatched images/rows (matched case-insensitively across `.JPG`/`.jpg`); `4` ungradable images (`adjudicated_gradable = 0`, missing DR grade) excluded, leaving **`1,744` evaluable images across `874` patients** (DR grades: `0`: `1,017`, `1`: `270`, `2`: `347`, `3`: `75`, `4`: `35`).
- **Pretraining Overlap:** RFMiD-trained models (`S0_frozen_qe`, `S4_dann_ft`, `S4_dann_qe_all3cams`) use ImageNet MobileNetV2 pretraining only (zero Messidor-2 overlap). `A4d` uses `ClementP/FundusDRGrading-vit_small_patch14_dinov2` (pretrained on APTOS, EyePACS, IDRiD, and DDR — zero RFMiD or Messidor-2 overlap).
- **Target Scope Caveat:** RFMiD labels any retinal disease (`46` conditions), whereas Messidor-2 labels only Diabetic Retinopathy (DR). Primary external target is **referable DR (`adjudicated_dr_grade >= 2`, `457/1,744 = 26.2%`)**; secondary is **any DR (`>= 1`, `727/1,744 = 41.7%`)**. Messidor-2 "negative" eyes may still harbor non-DR retinal pathologies.

### 3. External Dataset: ODIR-5K / OIA-ODIR (Training Set Only)
- **Official Challenge & Mirrors:** [ODIR-2019 Grand Challenge](https://odir2019.grand-challenge.org/dataset/), [GitHub (`nkicsl/OIA-ODIR`)](https://github.com/nkicsl/OIA-ODIR), and [Academic Torrents Mirror (`cf3b8d5ecdd4284eb9b3a80fcfe9b1d621548f72`)](https://academictorrents.com/details/cf3b8d5ecdd4284eb9b3a80fcfe9b1d621548f72). Uses the labeled `3,500`-patient training set (`ODIR-5K_Training_Annotations(Updated)_V2.xlsx`, matching `training annotation (English).xlsx`); test images have no public labels. No explicit dataset license is stated in the source repository or challenge page.
- **Label Rule & Completeness (`prepare_odir_labels.py`):** Locked before any model inference on ODIR: `abnormal = 1` if any non-quality finding keyword is present (`3,875` eyes); `abnormal = 0` for `'normal fundus'` without findings (`3,095` eyes); `30` quality-only/non-fundus eyes excluded (`lens dust`, `low image quality`, `optic disk photographically invisible`, `image offset`, `no fundus image`, `anterior segment image`). `0` MD5 overlap with RFMiD and `0` missing images/rows, yielding **`6,970` evaluable eyes across `3,499` patients** (`55.6%` prevalence).
- **Secondary DR Target:** `dr_eye = 1` for non-hypertensive, non-chorio, non-myopic `'retinopathy'` keywords (`1,801` DR eyes vs. `3,095` normal eyes; other diseases dropped -> `4,896` eyes / `2,830` patients). Because ODIR-5K's DR group includes mild nonproliferative DR (`552` eyes), it aligns closer to Messidor-2's **any DR (`>= 1`)** than to **referable DR (`>= 2`)**.
- **Pretraining Overlap:** Zero ODIR-5K overlap in ImageNet MobileNetV2 (`S0`/`S4`) or `ClementP/FundusDRGrading-vit_small_patch14_dinov2` (`A4d`).

---

## Method & Methodological Fixes

See [screening_anomaly/README.md](screening_anomaly/README.md) for full details. In summary:
1. **Audit Fixes (`run_baseline_e0_e5.py`)**:
   - **Normal-only anomaly fitting**: All anomaly scalers, PCA, colour gains, harmonization, `ConvRetinalAE`, `HybridFeatureAE`, `IsolationForest`, `NearestNeighbors`, quality Ridge regression, and reference medians/MADs are fitted strictly on normal training images (`n = 394`), with early stopping on normal validation (`n = 132`).
   - **Leak-free LOCO & imputation**: Train-only median imputation; LOCO excludes the held-out camera from feature scaling, PCA, harmonization, hyperparameter tuning (`C`, `lambda`), and threshold selection.
   - **95% Target Sensitivity**: Thresholds are locked on RFMiD `val` for `95%` target sensitivity (`S4_dann_qe_all3cams` trained on all 3 RFMiD cameras with locked hyperparameters `lam=0.1, C=0.003` is used for external scoring alongside `S0_frozen_qe`, `S4_dann_ft`, and `A4d`).
2. **Step 3 Screening & Anomaly Ablations (`run_screening_step3.py`, `run_anomaly_step3.py`)**: One-change-at-a-time ablations locked on RFMiD `val` before touching `test` or external cohorts.

---

## Setup & Reproduction

```bash
pip install numpy pandas scipy scikit-learn matplotlib opencv-python torch torchvision huggingface_hub safetensors kagglehub openpyxl
```

Place RFMiD (`Dataset1/`, `B. RFMiD_Challenge_Dataset/`, `train_labels.csv`, `val_labels.csv`, `test_labels.csv`) at the repository root, Messidor-2 (`IMAGES.zip.001`–`.004`, `messidor-2.csv`, `messidor_data.csv`) in `Validation Data/`, and ODIR-5K training images + `ODIR-5K_Training_Annotations(Updated)_V2.xlsx` in `ODIR/` (all ignored by `.gitignore`), then run:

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

## Summary of Results

### Internal RFMiD Results (Official Test Split, n = 631; Image-Level 95% CIs)
- **Corrected Internal RFMiD E0–E5 Anomaly Baselines (Normal-Only vs. Old All-Train)**:
  - `E0`: Raw `0.6183 → 0.8426`, Q-Adj `0.6930 → 0.8184`
  - `E2`: Raw `0.7235 → 0.8861`, Q-Adj `0.6543 → 0.8743` (`Sens 0.9643`, `Spec 0.3543`)
  - `E5`: Raw `0.7058 → 0.8743`, Q-Adj `0.6581 → 0.8511` (`Sens 0.9603`, `Spec 0.3622`)
- **Internal RFMiD Screening (Selected on `val`: `S4_dann_ft`)**: Test AUROC `0.9681` `[0.9540, 0.9810]`, AP `0.9919` `[0.9878, 0.9952]`, Sens `0.9663`, Spec `0.7402`, PPV `0.9365`, NPV `0.8468`, Brier `0.0807`, ECE `0.1045`. Paired diff vs. `S0_frozen_qe` (`0.9593`): `+0.0088` (`[-0.0021, +0.0197]`, `p = 0.121`).
- **Internal RFMiD LOCO Screening (Selected on `val`: `S4_dann_qe`)**: Mean held-out AUROC `0.8994` (`2048×1536`: `0.8234`, `2144×1424`: `0.9156`, `4288×2848`: `0.9592`), vs. `S0_frozen_qe` `0.8685` (`diff = +0.0309`, `[-0.0077, +0.0717]`, `p = 0.125`).
- **Internal RFMiD Anomaly Step 3 (Selected on `val` Q-Adj among zero-RFMiD-overlap encoders: `A4d_dinov2_retinal_patchcore`)**: Test Q-Adj AUROC `0.8276` `[0.7947, 0.8606]` (`Raw 0.8524 [0.8216, 0.8822]`), Sens `0.9365`, Spec `0.2441`; `A2_mobilenet_mahalanobis` reached `0.8650` Q-Adj / `0.8910` Raw on test (`0.8455` on val).

### External Validation (Messidor-2 & ODIR-5K; Patient-Cluster 95% CIs)
RFMiD-trained supervised screening models **did not generalize to either external dataset** under locked models and validation thresholds (no retraining or threshold adjustment):
- **Messidor-2 (`n = 1,744` gradable eyes / `874` patients; `4` ungradable excluded, `0` RFMiD MD5 overlap)**: On the primary target of **referable DR (`grade >= 2`, `26.2%` prevalence)**, screening AUROC dropped to **`0.6240–0.6744`** (`S0_frozen_qe`: `0.6240`, `S4_dann_ft`: `0.6561`, `S4_dann_qe_all3cams`: `0.6744`) while `A4d` PatchCore reached **`0.8157–0.8311`** (`0.8157` Raw, `0.8311` Q-Adj; `Spec 0.1204` Q-Adj). On secondary **any DR (`>= 1`, `41.7%` prev)**, AUROC was `0.5664–0.6003` for screening and `0.7129–0.7355` for `A4d`.
- **ODIR-5K (`n = 6,970` evaluable eyes / `3,499` patients; `30` quality-only excluded, `0` RFMiD MD5 overlap)**: On the primary target matching RFMiD `Disease_Risk` (**any abnormal eye, `55.6%` prev**), screening AUROC ranged from **`0.6521–0.6793`** (`S0_frozen_qe`: `0.6521`, `S4_dann_ft`: `0.6742`, `S4_dann_qe_all3cams`: `0.6793`; `Spec 0.1535–0.2588`) and `A4d` reached **`0.7181–0.7268`** (`0.7181` Raw, `0.7268` Q-Adj; `Spec 0.1767`). On secondary **DR vs. normal (`4,896` eyes / `2,830` patients, `36.8%` prev; includes mild DR, comparable to Messidor-2 `any DR >= 1`)**, screening AUROC was **`0.5587–0.5932`** (`S0`: `0.5587`, `S4_dann_ft`: `0.5746`, `S4_dann_qe_all3cams`: `0.5932`) and `A4d` reached **`0.6861–0.7075`**.
- **Saved external outputs & figure**: [external_messidor2_results.csv](screening_anomaly/results/external_messidor2_results.csv), [external_messidor2_paired_diff_ci.csv](screening_anomaly/results/external_messidor2_paired_diff_ci.csv), [external_messidor2_audit.json](screening_anomaly/results/external_messidor2_audit.json), [external_odir_results.csv](screening_anomaly/results/external_odir_results.csv), [external_odir_paired_diff_ci.csv](screening_anomaly/results/external_odir_paired_diff_ci.csv), [external_odir_by_size.csv](screening_anomaly/results/external_odir_by_size.csv), [external_odir_audit.json](screening_anomaly/results/external_odir_audit.json), [odir_keyword_counts.csv](screening_anomaly/results/odir_keyword_counts.csv), and [fig_supp_external_validation.png](screening_anomaly/figures/fig_supp_external_validation.png).

Full internal tables and figures are in [screening_anomaly/README.md](screening_anomaly/README.md), [screening_anomaly/results/](screening_anomaly/results/), and [screening_anomaly/figures/](screening_anomaly/figures/):
- [Pipeline Diagram](screening_anomaly/figures/fig1_pipeline_overview.png)
- [RFMiD Test ROC / PR Curves](screening_anomaly/figures/fig2_roc_pr_curves.png)
- [RFMiD Test Confusion Matrices](screening_anomaly/figures/fig3_confusion_matrices.png)
- [RFMiD Test & LOCO Calibration Curves](screening_anomaly/figures/fig4_calibration.png)
- [RFMiD Per-Camera & LOCO Performance](screening_anomaly/figures/fig5_per_camera_and_loco.png)
- [RFMiD Anomaly Baselines & Step 3 Comparison](screening_anomaly/figures/fig7_anomaly_comparison.png)
- [Supplementary External Validation (Messidor-2 & ODIR-5K)](screening_anomaly/figures/fig_supp_external_validation.png)

---

## Limitations

1. **DANN gains are not statistically clear internally**: On RFMiD, neither `S4_dann_ft - S0_frozen_qe` (`+0.0088`, `p = 0.121`) nor LOCO `S4_dann_qe - S0_frozen_qe` (`+0.0309`, `p = 0.125`) is statistically significant.
2. **External transfer & poor threshold transfer**: RFMiD-trained screening performance did not generalize to either external dataset (Messidor-2 or ODIR-5K). Fixed RFMiD `95%`-sensitivity thresholds also fail to preserve target sensitivity/specificity across RFMiD cameras (`S4_dann_ft` sensitivity `0.7895` on `2048×1536`; LOCO `S4_dann_qe` sensitivity `0.5789` on `2048×1536` and specificity `0.0938` on `2144×1424`) and across external cohorts with miscalibrated probabilities.
3. **Image-level CIs on RFMiD**: RFMiD lacks patient IDs and eye laterality, so patient-level split leakage cannot be audited and RFMiD CIs are image-level (unlike Messidor-2 and ODIR-5K CIs, which are patient-clustered across `874` and `3,499` patients).
4. **High disease prevalence & label mismatch**: RFMiD test prevalence is `79.9%` (`92.7%` on `2144×1424`), inflating internal PPV/AP. Conversely, Messidor-2 labels only DR, so non-DR pathology in Messidor-2 "negatives" may be flagged by an all-disease detector.
5. **Augmentation choice used all cameras**: In `run_screening_step3.py`, `use_aug_for_s4 = True` was chosen from full-`val` (`S3 >= S2`) before LOCO, even though `lam`, `C`, scaling, PCA, and thresholds were tuned strictly within training cameras.

---

## Licensing & Citations

- **Code License:** Not selected (no open-source code license has been chosen yet for the code in this repository).
- **RFMiD Dataset License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**), applicable to the RFMiD dataset (see [LICENSE.txt](LICENSE.txt)).
- **Messidor-2 Terms:** Distributed by ADCIS under a non-commercial academic EULA (images are not redistributed here).
- **ODIR-5K / OIA-ODIR Terms:** No explicit license is stated on the ODIR-2019 challenge page, GitHub repository (`nkicsl/OIA-ODIR`), or Academic Torrents mirror (images and labels are not redistributed here).
- **Citations:**
  - Pachade, S., Porwal, P., Thulkar, D., Kokare, M., Deshmukh, G., Sahasrabuddhe, V., Giancardo, L., & Meriaudeau, F. (2021). *Retinal Fundus Multi-Disease Image Dataset (RFMiD): A Dataset for Multi-Disease Detection Research.* **Data**, 6(2), 14. DOI: [`10.3390/data6020014`](https://doi.org/10.3390/data6020014)
  - Pachade, S., Porwal, P., Thulkar, D., Kokare, M., Deshmukh, G., et al. (2020). *Retinal Fundus Multi-disease Image Dataset (RFMiD).* **IEEE DataPort**. DOI: [`10.21227/s3g7-st65`](https://dx.doi.org/10.21227/s3g7-st65)
  - Decencière, E., Zhang, X., Cazuguel, G., et al. (2014). *Feedback on a publicly distributed image database: the Messidor database.* **Image Analysis & Stereology**, 33(3), 231–234. DOI: [`10.5566/ias.1155`](https://doi.org/10.5566/ias.1155)
  - Krause, J., Gulshan, V., Rahimy, E., et al. (2018). *Grader variability and the importance of reference standards for evaluating machine learning models for diabetic retinopathy.* **Ophthalmology**, 125(8), 1264–1272. DOI: [`10.1016/j.ophtha.2018.01.034`](https://doi.org/10.1016/j.ophtha.2018.01.034)
  - Li, N., Li, T., Hu, C., Wang, K., & Kang, H. (2021). *A Benchmark of Ocular Disease Intelligent Recognition: One Shot for Multi-disease Detection.* arXiv:[`2102.07978`](https://arxiv.org/abs/2102.07978)
