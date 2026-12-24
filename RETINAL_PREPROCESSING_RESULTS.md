# RFMiD preprocessing comparison and artefact audit

**Run date:** 14 December 2026  
**Dataset:** RFMiD, deduplicated image set; official train/validation/test splits 1,905 / 634 / 631.  
**Purpose:** preserve the historical preprocessing as `v1`, add `v2`, and measure preprocessing changes, camera shortcuts, and label-free pathology/artefact candidate features.

## Summary

The legacy `v1` path remains the default and its saved baseline artifacts were preserved. `v2` is an opt-in path combining source-scale sharpness measurement, FOV-aware illumination normalization, and mask-aware morphology. New versions use separate caches and outputs. A corrected mask-padding implementation was rerun for illumination and combined `v2`; those corrected results are the ones reported below.

There is no single winner across tasks. The illumination-only ablation (E2) had the strongest raw anomaly AUROC (0.724 vs 0.618 for E0), but the quality-adjusted anomaly score was lower (0.654 vs 0.693). Combined `v2` (E4) kept the supervised quality-plus-embedding result essentially level with baseline (0.960 vs 0.960), while lowering measured sharpness dependence after quality adjustment (eta-squared 0.0025 vs 0.0061). Higher-resolution E5 did not improve the selected supervised AUROC (0.956). Thus the data support a specific tradeoff, not a blanket improvement claim.

The split-safe held-camera supervised evaluation is substantially harder than ordinary random test evaluation: mean AUROC across held-camera test folds was 0.873 for E5 quality-plus-embedding. Camera remains highly predictable from the embeddings (test balanced accuracy 0.953 in E5), so embedding features still encode camera information even though cluster-camera NMI is low.

## Protocol and safeguards

- The unsupervised pipeline chooses preprocessing-related model settings, clustering, and anomaly scores without labels. Labels are read only for post-hoc audits after the unsupervised predictions and report have been written.
- Supervised models use official train rows for fitting, validation rows for selection, and official test rows for reporting.
- Camera-held-out evaluation was corrected to train on official **train rows** from the other cameras and score official **test rows** from the held camera. Earlier held-camera tables included non-held official test rows in training; those historical tables remain untouched and are not used here.
- Camera identity and dimensions are used for shortcut auditing and stratification, not pathology labels for preprocessing selection. The camera categories are derived from source dimensions.
- E6 and E7 were supervised feature extensions on the frozen E5 representation; the unsupervised E5 scores are therefore shared, not rerun as separate E6/E7 unsupervised experiments.
- E7 thresholds each artefact score at its training-set 95th percentile. Flags are descriptive and do not remove images.

## E0–E5 comparison

Values are official test results. AUROC confidence intervals are 95% bootstrap intervals. `Raw` and `Q-adjusted` are the unsupervised anomaly scores; `Q+emb` is the selected supervised quality-plus-embedding score (E5 selection was embedding-only by validation). `Sharpness eta²` is the primary cluster association; the quality-adjusted column is the residual association after the specified quality adjustment. `Cluster ARI` is bootstrap stability.

| Experiment | Raw anomaly AUROC (95% CI) | Q-adjusted anomaly AUROC (95% CI) | Sharp-only AUROC | Supervised Q+emb AUROC (95% CI) | Macro disease AUROC / AP | Camera NMI | Sharpness eta² → adjusted | Cluster k / silhouette / ARI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 `v1` baseline | .618 [.564, .668] | .693 [.638, .744] | .757 | .960 [.944, .973] | .842 / .387 | .022 | .343 → .0061 | 4 / .176 / .708 |
| E1 sharpness | .636 [.581, .683] | .666 [.610, .721] | .785 | .957 [.940, .970] | .837 / .391 | .022 | .330 → .0033 | 5 / .122 / .721 |
| E2 illumination | **.724 [.678, .767]** | .654 [.601, .703] | .757 | **.960 [.944, .974]** | .826 / .368 | .027 | .255 → .0143 | 3 / .137 / .913 |
| E3 morphology | .644 [.590, .691] | .662 [.604, .717] | .757 | .956 [.939, .970] | .837 / .393 | .020 | .423 → .0067 | 5 / .124 / .727 |
| E4 combined `v2` | .716 [.668, .760] | .656 [.604, .706] | .785 | **.960 [.944, .974]** | .826 / .369 | .027 | .224 → **.0025** | 3 / .137 / **.950** |
| E5 `v2` high resolution | .706 [.658, .752] | .658 [.609, .711] | .785 | .956 [.940, .973] | .830 / .382 | .029 | .237 → .0027 | 3 / .141 / .930 |

The low raw `v1` to E2 anomaly score increase does not carry through to the quality-adjusted score. E4 has lower sharpness association after adjustment and greater bootstrap cluster stability than baseline, but it also changes the selected cluster count and yields lower silhouette. These are complementary diagnostics, not interchangeable success measures.

### Cluster visualization

The corrected E2/E4/E5 runs did not save t-SNE coordinates, so this comparison uses a two-component PCA projection of each run's saved latent representation. PCA is fit on the training rows only; colors show the selected cluster or camera group. The axes are fit independently per row and should be read as a visualization, not as comparable effect sizes across runs.

![PCA projections of E0, E4, and E5 latent clusters and camera groups](/E:/PENDRIVE/rfmid_outputs/preproc_comparison/cluster_pca_comparison.png)

## E5–E7 extensions

| Experiment | Selected supervised feature set | Test AUROC (95% CI) | Pathology candidate only | Artefact scores only | Macro disease AUROC / AP |
|---|---|---:|---:|---:|---:|
| E5 high resolution | embedding | .956 [.940, .973] | — | — | .830 / .382 |
| E6 pathology candidates | camera + quality + embedding + candidates | .958 [.941, .973] | .890 | — | .836 / .389 |
| E7 add artefact scores | camera + quality + embedding + candidates | .958 [.941, .972] | .890 | .843 | .836 / .389 |

The selected E6/E7 feature set improves AUROC by about .002 over E5; the confidence intervals overlap heavily and this is not evidence of a reliable gain. Adding artefact scores did not change the selected feature set or headline AUROC. The pathology features are heuristic multi-scale vesselness and bright/dark candidate summaries, not lesion masks or clinical diagnoses.

E7 test-set flag rates were: flare/reflection 2.5%, peripheral reflection 3.3%, color cast 7.0%, overexposure 3.0%, underexposure 9.0%, blur 5.7%, and boundary artefact 3.3%. Rates differ by camera for some flags (for example, color-cast flag rate was about 12.9% for 2048×1536 and 11.7% for 4288×2848; blur was about 0.8% and 9.9%, respectively). These are threshold exceedances under image heuristics, not verified artefact diagnoses.

## E8: external foundation model

E8 was not run. No RETFound checkpoint was present in the workspace. The official project describes a ViT-Large/16 retinal foundation model, and its paper describes pretraining on large collections of CFP and OCT; the available model-card variant is marked CC BY-NC 4.0. Before an E8 comparison, the exact checkpoint and its terms need review, and possible pretraining overlap with RFMiD must be audited. Sources: [official RETFound repository](https://github.com/rmaphoh/RETFound), [Nature paper](https://www.nature.com/articles/s41586-023-06555-x), [RETFound model card](https://huggingface.co/YukunZhou/RETFound_mae_meh).

## Reproduction

Run from the repository root. All variants use separate output/cache directories; baseline artifacts are protected unless `--overwrite` is explicitly provided.

```powershell
# Baseline v1 (the default; an existing historical output routes to rfmid_outputs/v1/opt)
python train_rfmid_unsupervised.py --root E:\PENDRIVE --preproc v1 --labels_dir E:\PENDRIVE

# Isolated ablations and combined v2
python train_rfmid_unsupervised.py --root E:\PENDRIVE --preproc e1 --labels_dir E:\PENDRIVE
python train_rfmid_unsupervised.py --root E:\PENDRIVE --preproc e2 --labels_dir E:\PENDRIVE
python train_rfmid_unsupervised.py --root E:\PENDRIVE --preproc e3 --labels_dir E:\PENDRIVE
python train_rfmid_unsupervised.py --root E:\PENDRIVE --preproc v2 --labels_dir E:\PENDRIVE

# E5 higher resolution; 16-image batches fit the tested 8 GB GPU
python train_rfmid_unsupervised.py --root E:\PENDRIVE --preproc v2 --resolution high --batch 16 --labels_dir E:\PENDRIVE

# Candidate extraction and artifact scoring for E6/E7
python pathology_candidates.py --root E:\PENDRIVE
python artefact_detection.py --root E:\PENDRIVE

# Supervised E6 and E7 feature extensions on the frozen E5 representation
python supervised_track.py --pred E:\PENDRIVE\rfmid_outputs\v2_maskpad_high\opt\rfmid_predictions_opt.csv --emb E:\PENDRIVE\rfmid_outputs\v2_maskpad_high\mobilenetv2_embs.npy --pathology_features E:\PENDRIVE\rfmid_outputs\v2_maskpad_high\pathology_candidate_features.csv --out E:\PENDRIVE\rfmid_outputs\e6_pathology_maskpad\supervised_noleak
python supervised_track.py --pred E:\PENDRIVE\rfmid_outputs\v2_maskpad_high\opt\rfmid_predictions_opt.csv --emb E:\PENDRIVE\rfmid_outputs\v2_maskpad_high\mobilenetv2_embs.npy --pathology_features E:\PENDRIVE\rfmid_outputs\v2_maskpad_high\pathology_candidate_features.csv --artefact_features E:\PENDRIVE\rfmid_outputs\v2_maskpad_high\artefact_features.csv --out E:\PENDRIVE\rfmid_outputs\e7_artefact_maskpad\supervised_noleak

# Rebuild the comparison tables and figures from saved outputs
python summarize_preprocessing.py --root E:\PENDRIVE
```

The current code does not automatically run the external E8 model. The detailed machine-readable comparison and figures, including `cluster_pca_comparison.png`, are in [rfmid_outputs/preproc_comparison](/E:/PENDRIVE/rfmid_outputs/preproc_comparison).

## Limitations and artifacts

The available manifest does not provide patient identifiers, so patient-level split integrity cannot be independently assessed. Camera classes are dimension-based and may conflate acquisition device and image processing. The E6/E7 measures are image-level heuristics and have not been validated against expert masks or artefact annotations. The observed test results describe this dataset and split; they do not establish clinical utility or external-site generalization.

Corrected E2/E4/E5 caches and outputs are saved separately as `e2_maskpad`, `v2_maskpad`, and `v2_maskpad_high`. Earlier first-pass runs remain preserved in their original directories for audit. Historical baseline artifacts remain in their original paths. The comparison script and figures are generated from the corrected outputs listed above.
