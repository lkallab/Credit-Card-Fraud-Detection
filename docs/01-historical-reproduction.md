# Historical research and reproduction

**Scope:** archival analysis of a collaborative CS4442 undergraduate investigation, followed by a separately developed independent study. The recovered report is a draft, not a verified final submission. The original team jointly explored the problem; individual algorithm ownership is not established. Do not attribute the original work solely to the independent investigator. Team names and permission to redistribute group materials remain to be confirmed.

## Recovered evidence

- `CS4442 PROJECT.docx`: draft research report, including discussion of SVM, KNN and XGBoost; no final formatted paper was recovered.
- `DataProcessing Notebook - new original.ipynb`: saved XGBoost experiments and feature selection.
- `DataProcessing Notebook one.ipynb`: alternative feature-selection workflow; no final classifier evaluation in this notebook.
- `reproduced_xgboost.ipynb`, `reproduced_feature_selection.ipynb`: later executions of private copies with dataset-path adaptation and a modern environment. Historical package versions are unknown. Original files were preserved.

The dataset contains 284,807 transactions with 492 positive labels; removing 1,081 exact duplicate rows leaves 283,726 records, including 473 fraud cases. Historical notebooks apply log1p to Amount and standardize Time and Amount before splitting. The non-stratified 70/30 split uses seed 42 and yields 198,608 training and 85,118 test rows (339 and 134 fraud cases). Historical undersampling balances training classes (339 each); hybrid SMOTE at minority/majority ratio .2 followed by random undersampling at .5 yields 79,306 legitimate and 39,653 fraud training rows.

## Reproduction results

| run         | sampling   |    TN |   FP |   FN |   TP |     F1 |    MCC |   ROC_AUC |
|:------------|:-----------|------:|-----:|-----:|-----:|-------:|-------:|----------:|
| Original    | None       | 84977 |    7 |   36 |   98 | 0.8201 | 0.8260 |    0.9695 |
| Original    | Under      | 82259 | 2725 |   15 |  119 | 0.0799 | 0.1888 |    0.9787 |
| Original    | Hybrid     | 84809 |  175 |   25 |  109 | 0.5215 | 0.5578 |    0.9663 |
| Re-executed | None       | 84977 |    7 |   36 |   98 | 0.8201 | 0.8260 |    0.9734 |
| Re-executed | Under      | 82474 | 2510 |   15 |  119 | 0.0861 | 0.1967 |    0.9773 |
| Re-executed | Hybrid     | 84919 |   65 |   24 |  110 | 0.7120 | 0.7178 |    0.9790 |

F1 and MCC above are recomputed from the notebook confusion matrices, not copied from rounded classification reports. The unsampled confusion matrix reproduces exactly despite changed feature counts and AUC; hybrid false positives fall from 175 to 65. These are descriptive historical results, not evidence of unbiased prospective performance.

| Notebook/workflow | Saved feature count | Re-executed count | Jaccard overlap |
|---|---:|---:|---:|
| First notebook | 8 | 20 | 0.4000 |
| Second, unsampled | 14 | 22 | 0.6364 |
| Second, undersampled | 15 | 11 | 0.7333 |
| Second, hybrid | 23 | 19 | 0.8261 |

## Methodological discrepancies

First notebook uses MI > .001 on full data followed by XGBoost RFECV with accuracy, then splits and samples. Full-data fitting permits test labels to affect selection. Second notebook splits before feature selection but fits scaling before splitting and resamples before feature-selection CV; synthetic or related observations can cross internal folds. MI cutoffs and elimination steps differ across its conditions, confounding comparisons. MI random seeds were not fixed. The draft mentions MI > .1 and claims hybrid superiority, whereas the saved first notebook uses .001 and its unsampled F1 exceeds the hybrid result. The draft also describes SVM/KNN and supervised/unsupervised approaches; recovered notebooks do not independently establish those classifier results or an unsupervised implementation. Treat draft-only claims as unverified, not as final paper findings.

## Interpretation

The changes across executions do not isolate a single cause: library changes, unseeded MI and estimator behavior may contribute. This is cross-environment reproducibility, not a test of same-environment randomness. The independent study consequently fixes seeds, separates training from validation transformations, controls sampling and classifier settings, and explicitly evaluates subset stability. Historical performance must not be directly compared as a controlled improvement because split, selection, hyperparameters and evaluation protocol differ.

## Source status

The original notebooks and report remain private. This document describes verified observations and derived aggregate metrics; it does not reproduce proprietary group materials. Dataset rights and original team attribution should be resolved before public distribution.
