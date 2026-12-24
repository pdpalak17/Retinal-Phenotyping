# Retinal Phenotyping (RFMiD)

Unsupervised retinal phenotyping, camera-shortcut auditing, preprocessing ablation, and supervised disease-screening benchmarks on the **Retinal Fundus Multi-Disease Image Dataset (RFMiD)**.

The repository separates an **unsupervised computer-vision & representation-learning pipeline** (designed and selected strictly without disease labels, with labels read only once in a frozen post-hoc audit) from a **supervised shortcut-ladder benchmark** that evaluates how camera identity, hand-crafted biomarkers, CNN embeddings, and label-free candidate/artefact heuristics contribute to disease screening and cross-camera generalization.

---

## Repository Structure

```text
.
├── train_rfmid_unsupervised.py          # Main unsupervised pipeline (E0-E5): dedup, CV biomarkers, ConvAE, HybridAE, clustering, anomaly detection, post-hoc audit
├── supervised_track.py                  # Supervised shortcut ladder, per-camera, held-out camera & per-disease evaluation
├── pathology_candidates.py              # Label-free multi-scale vesselness, bright/dark candidates & optic-disc/macula heuristic cues (E6)
├── artefact_detection.py                # Label-free flare, peripheral reflection, color cast, exposure, blur & boundary artefact scores (E7)
├── summarize_preprocessing.py           # Rebuilds E0-E7 comparison CSVs and diagnostic figures from frozen outputs
├── RETINAL_PREPROCESSING_RESULTS.md     # Detailed E0-E7 results, protocol safeguards, and limitations
├── OUTPUT_FIGURE_GALLERY.md             # Inventory of generated figures under rfmid_outputs/
├── RF.docx                              # Project notes / document
├── Unsupervised Retinal Phenotyping Report.docx  # Full written report
├── LICENSE.txt                          # RFMiD dataset license (CC BY 4.0)
├── sup_emb/                             # Baseline supervised track outputs (unharmonized)
├── sup_emb_harm/                        # Harmonized supervised track outputs
└── rfmid_outputs/                       # Frozen experiment CSVs, JSON reports, and PNG figures (caches/weights excluded)
    ├── opt/                             # E0 v1 baseline outputs
    ├── e1/opt/                          # E1 source-scale sharpness ablation
    ├── e2_maskpad/opt/                  # E2 FOV-aware illumination normalization ablation
    ├── e3/opt/                          # E3 mask-aware morphology ablation
    ├── v2_maskpad/opt/                  # E4 combined v2 preprocessing
    ├── v2_maskpad_high/opt/             # E5 v2 at high resolution (384 px / 256 px)
    ├── e6_pathology_maskpad/            # E6 supervised extension with pathology candidates
    ├── e7_artefact_maskpad/             # E7 supervised extension with artefact scores
    ├── preproc_comparison/              # Aggregated E0-E7 comparison tables and plots
    └── snapshots/                       # Historical CPU/GPU/labelled baseline snapshots
```

> **Note:** Raw RFMiD images (`Dataset1/`, `B. RFMiD_Challenge_Dataset/`), label CSVs (`train_labels.csv`, `val_labels.csv`, `test_labels.csv`), preprocessed `.npz` caches, `.npy` embeddings, and `.pt` checkpoints are excluded via `.gitignore`.

---

## Pipeline Overview

### 1. Unsupervised Pipeline (`train_rfmid_unsupervised.py`)
1. **Discovery & MD5 De-duplication**: Scans RFMiD Dataset A and Dataset B, verifies identical pairs by MD5 (`3,170` unique images across official splits: `1,905` train / `634` val / `631` test), and tracks camera groups from native dimensions (`2144×1424`, `2048×1536`, `4288×2848`).
2. **ROI Cropping & 23 CV Features**: Crops the non-black fundus FOV and extracts color, LAB, sharpness (`laplacian_var`, `sobel_energy`), contrast (`clahe_std`), and morphological (`tophat`, `blackhat`) biomarkers.
   - `v1` (`E0`): Historical baseline preprocessing.
   - `e1` (`E1`): Source-scale sharpness computed on a 512 px FOV crop.
   - `e2` (`E2`): FOV-aware illumination normalization with nearest-valid exterior reflection.
   - `e3` (`E3`): Mask-aware top-hat / black-hat morphology excluding boundary edge artefacts.
   - `v2` (`E4` / `E5`): Combines `E1 + E2 + E3` at standard (`128` px AE / `224` px MobileNetV2) or high (`256` px AE / `384` px MobileNetV2) resolution.
3. **Color Harmonization & Embeddings**: Computes FOV masks and per-camera color gains (shrunk toward global train stats with shrinkage `tau=30`), then extracts L2-normalized MobileNetV2 embeddings.
4. **Autoencoders**:
   - `ConvRetinalAE`: FOV-masked MSE + `0.1 * L1` + `0.1 * (1 - SSIM)` reconstruction loss with flip augmentation and early stopping.
   - `HybridFeatureAE`: Width sweep (`dims` 8, 16, 32) over block-weighted `[biomarkers, MobileNetV2, ConvAE latent]` vs. PCA baseline.
5. **Clustering & Anomaly Scoring**: Composite label-free `k` selection, bootstrap ARI stability, camera NMI, quality-adjusted clustering (`cluster_id_qresid`), and six anomaly detectors (`conv_masked_mse`, `conv_peak_err`, `hybrid_recon_err`, `pca_recon_err`, `iso_forest`, `knn_dist`) combined via per-camera robust z-scores (`combined_anomaly_rz`) and quality-residualized scores (`combined_anomaly_qadj`).
6. **Post-hoc Label Audit (`--labels_dir`)**: Optional read-only evaluation run *after* all predictions and reports are frozen on disk.

### 2. Supervised Shortcut Audit (`supervised_track.py`)
Fits logistic regression (with validation-selected `C`) and shallow gradient-boosted trees (`HistGradientBoostingClassifier`) on official `train` -> `val` -> `test` splits across feature rungs (`camera`, `quality`, `emb`, `quality+emb`, `camera+quality+emb`, plus optional `pathology_candidates` and `artefact_scores`), alongside within-camera, split-safe leave-one-camera-out, and per-disease one-vs-rest evaluations.

---

## Setup & Dependencies

Python 3.10+ with:
```bash
pip install numpy pandas scipy scikit-learn matplotlib opencv-python torch torchvision
```

### Dataset Layout (Not Included in Repo)
Download the RFMiD dataset and place it under a root directory (e.g. `.`):
```text
<root>/
├── Dataset1/A. RFMiD_All_Classes_Dataset/1. Original Images/{a. Training Set, b. Validation Set, c. Testing Set}/
├── B. RFMiD_Challenge_Dataset/B. RFMiD_Challenge_Dataset/1. Original Images/{a. Training Set, b. Validation Set, c. Testing Set}/
├── train_labels.csv
├── val_labels.csv
└── test_labels.csv
```

---

## Usage

Run from the repository root (pass `--overwrite` if writing into an existing output folder):

```bash
# 1. Baseline unsupervised run (v1 / E0) with post-hoc label audit
python train_rfmid_unsupervised.py --root . --preproc v1 --labels_dir .

# 2. Preprocessing ablations (E1-E4) and high-resolution v2 (E5)
python train_rfmid_unsupervised.py --root . --preproc e1 --labels_dir .
python train_rfmid_unsupervised.py --root . --preproc e2 --labels_dir .
python train_rfmid_unsupervised.py --root . --preproc e3 --labels_dir .
python train_rfmid_unsupervised.py --root . --preproc v2 --labels_dir .
python train_rfmid_unsupervised.py --root . --preproc v2 --resolution high --batch 16 --labels_dir .

# 3. Label-free pathology candidate & artefact feature extraction (for E6 / E7)
python pathology_candidates.py --root .
python artefact_detection.py --root .

# 4. Supervised shortcut ladder (standalone or E6/E7 extensions on frozen E5 outputs)
python supervised_track.py --pred rfmid_outputs/opt/rfmid_predictions_with_labels.csv --emb rfmid_outputs/mobilenetv2_embs.npy --out sup_emb
python supervised_track.py --pred rfmid_outputs/opt/rfmid_predictions_with_labels.csv --emb rfmid_outputs/mobilenetv2_embs.npy --harmonize --out sup_emb_harm

python supervised_track.py ^
  --pred rfmid_outputs/v2_maskpad_high/opt/rfmid_predictions_with_labels.csv ^
  --emb rfmid_outputs/v2_maskpad_high/mobilenetv2_embs.npy ^
  --pathology_features rfmid_outputs/v2_maskpad_high/pathology_candidate_features.csv ^
  --out rfmid_outputs/e6_pathology_maskpad/supervised_noleak

python supervised_track.py ^
  --pred rfmid_outputs/v2_maskpad_high/opt/rfmid_predictions_with_labels.csv ^
  --emb rfmid_outputs/v2_maskpad_high/mobilenetv2_embs.npy ^
  --pathology_features rfmid_outputs/v2_maskpad_high/pathology_candidate_features.csv ^
  --artefact_features rfmid_outputs/v2_maskpad_high/artefact_features.csv ^
  --out rfmid_outputs/e7_artefact_maskpad/supervised_noleak

# 5. Rebuild E0-E7 comparison tables and figures from saved outputs
python summarize_preprocessing.py --root .
```

---

## Key Results (Official Test Split, n = 631)

| Experiment | Raw Anomaly AUROC | Q-Adj Anomaly AUROC | Supervised Best AUROC | Macro Disease AUROC / AP | Cluster k / ARI | Camera NMI (Test) |
|---|---:|---:|---:|---:|---:|---:|
| **E0** `v1` baseline | 0.618 | **0.693** | 0.960 | **0.842** / 0.387 | 4 / 0.708 | 0.022 |
| **E1** sharpness | 0.636 | 0.666 | 0.957 | 0.837 / 0.391 | 5 / 0.721 | 0.022 |
| **E2** illumination | **0.723** | 0.654 | **0.960** | 0.826 / 0.368 | 3 / 0.913 | 0.027 |
| **E3** morphology | 0.644 | 0.662 | 0.956 | 0.837 / **0.393** | 5 / 0.727 | **0.020** |
| **E4** combined `v2` | 0.716 | 0.656 | **0.960** | 0.826 / 0.369 | 3 / **0.950** | 0.027 |
| **E5** `v2` high-res | 0.706 | 0.658 | 0.956 | 0.830 / 0.382 | 3 / 0.930 | 0.029 |
| **E6** + pathology candidates | — | — | 0.958 | 0.836 / 0.389 | — | — |
| **E7** + artefact scores | — | — | 0.958 | 0.836 / 0.389 | — | — |

- Combined `v2` (`E4`) increases bootstrap cluster stability (`0.708 -> 0.950` ARI) and lowers quality-adjusted sharpness dependence (`eta^2` `0.0061 -> 0.0025`) while maintaining supervised screening AUROC (`0.960`).
- Camera identity remains strongly decodable from frozen embeddings (e.g., test balanced accuracy `0.953` in `E5`), and split-safe leave-one-camera-out evaluation yields mean test AUROC `0.873` (`E5` `quality+emb`), highlighting residual domain shift across imaging devices.

See [RETINAL_PREPROCESSING_RESULTS.md](RETINAL_PREPROCESSING_RESULTS.md) for full confidence intervals and analysis, and [OUTPUT_FIGURE_GALLERY.md](OUTPUT_FIGURE_GALLERY.md) for all generated figures.

---

## License & Attribution

The RFMiD dataset is licensed under the **Creative Commons Attribution 4.0 International License (CC BY 4.0)** by Samiksha Pachade, Prasanna Porwal, and Manesh Kokare; see [LICENSE.txt](LICENSE.txt).
