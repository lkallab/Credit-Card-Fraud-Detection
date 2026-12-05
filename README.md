# Credit Card Fraud Detection

## A Leakage-Aware Machine Learning Investigation

A reproducible machine learning research project investigating imbalanced
classification, dimensionality reduction, feature selection stability,
decision threshold optimization, and cost-sensitive fraud detection.

The project originated in collaborative undergraduate research and was
subsequently extended through an independent investigation focused on
methodological integrity, reproducibility, and computational performance.

## Key Results

| Research finding | Observed result |
|---|---:|
| Primary held-out XGBoost precision | 95.71% |
| Primary held-out XGBoost recall | 70.53% |
| Primary held-out XGBoost F1 | 81.21% |
| Primary false alerts / test transactions | 3 / 56,746 |
| MI-reduced XGBoost held-out AP | 0.7968 |
| KNN dimensionality reduction | 73.33% |
| KNN development batch inference speedup | Approximately 7.6x |
| Top-eight MI feature subset stability | 15/15 partitions |
| Hypothetical cost reduction at 50:1 | 37.56% |

The predefined primary reference model detected 67 of 95 fraudulent
test transactions while generating three false alerts.

All final operating policies were frozen before held-out evaluation.

## Research Contributions

- Historical experiment reconstruction and reproducibility analysis.
- Leakage-aware preprocessing and feature selection.
- Controlled comparison of four trainable classifiers and a majority baseline.
- Random undersampling and hybrid SMOTE-undersampling evaluation.
- Nested mutual information and recursive feature elimination.
- Feature subset stability analysis across repeated partitions.
- Nested decision threshold optimization.
- Hypothetical economic cost-sensitive evaluation.
- Frozen held-out evaluation with bootstrap uncertainty intervals.

## Dataset

The research uses the MLG-ULB Credit Card Fraud Detection dataset:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

The original dataset contains 284,807 transactions and 492 fraud cases.

After removing 1,081 exact duplicate rows, the experimental dataset
contains 283,726 transactions and 473 fraud cases.

The dataset is not distributed with this repository.

## Experimental Design

| Property | Configuration |
|---|---|
| Development transactions | 226,980 |
| Held-out test transactions | 56,746 |
| Development fraud cases | 378 |
| Test fraud cases | 95 |
| Development cross-validation | 5 stratified folds |
| Random seed | 42 |
| Primary ranking metric | Average Precision |
| Bootstrap repetitions | 1,000 |

## Independent Experiments

| Experiment | Objective |
|---|---|
| E1 | Baseline classification |
| E2 | Controlled sampling comparison |
| E3 | Feature selection comparison |
| E4 | Feature selection stability |
| E5 | Nested decision threshold optimization |
| Final evaluation | Frozen model and operating policy assessment |

## Repository Structure

    .github/workflows/    Automated testing workflow
    docs/                 Technical research documentation
    evidence/             Preserved aggregate experimental results
    scripts/              Experiment execution utilities
    src/                  Independent research implementation
    tests/                Automated test suite
    requirements.txt      Direct research dependencies
    requirements-lock.txt Original research environment snapshot

New experiment outputs are written to results/, which is excluded
from version control. Published evidence is preserved separately.

## Documentation

- [Historical research and reproduction](docs/01-historical-reproduction.md)
- [Research methodology](docs/02-research-methodology.md)
- [Experimental results](docs/03-experimental-results.md)
- [Software architecture](docs/04-software-architecture.md)
- [Technical research paper](docs/05-technical-research-paper.md)
- [Evidence index](docs/06-evidence-index.md)
- [Feature selection protocol](docs/E3-E4-protocol.md)
- [Threshold optimization protocol](docs/E5-protocol.md)
- [Final evaluation protocol](docs/V5-final-protocol.md)

## Installation

Python 3.13.1 was used for the recorded independent experiments.

Create a virtual environment and install the direct dependencies:

    python -m venv .venv

Activate the environment using the appropriate command for your platform.

    python -m pip install -r requirements.txt
    python -m pip check

The complete original Windows research environment is preserved in
requirements-lock.txt.

## Automated Testing

    python -m pytest tests -v

The test suite contains 38 automated tests and uses synthetic data.
The original transaction dataset is not required for unit testing.

## Reproducing the Research

Acquire the original dataset separately and inspect src/config.py
for the expected dataset location and SHA-256 checksum.

Use a separate reproduction workspace for new experiments.

    python -m scripts.run_experiments --stage baseline
    python -m scripts.run_experiments --stage sampling
    python -m scripts.run_feature_selection
    python -m scripts.run_feature_selection --selection-only --cv-seeds 42 43 44
    python -m scripts.run_thresholds

Consult the experimental protocol documents for detailed configurations.

Final evaluation is separated into preparation and evaluation stages:

    python -m scripts.run_final_evaluation prepare
    python -m scripts.run_final_evaluation evaluate --confirm-frozen

Review the frozen protocol before executing the evaluation command.
The implementation prevents accidental repeated held-out evaluation.

Never remove the evaluation safeguard to tune models against test results.

## Research Limitations

- Retrospective evaluation of historical transactions.
- The dataset was previously examined in the original academic research.
- Random stratified splitting does not establish temporal generalization.
- Anonymized PCA variables limit feature interpretation.
- Only 95 fraudulent transactions are present in the held-out partition.
- Bootstrap intervals are conditional on the fitted models and test distribution.
- Economic cost ratios are hypothetical.
- Batch inference benchmarks do not establish production readiness.

## Attribution

The original investigation was collaborative undergraduate research.
The independent research extension, experimental framework, and subsequent
evaluation are presented separately in this repository.

Original collaborative reports and notebooks are not redistributed.

## Publication Boundaries

This repository contains independently developed research code,
documentation, automated tests, and aggregate experimental evidence.

Raw transaction data, original collaborative notebooks, private fitted
models, and individual prediction score exports are excluded.

This is an independent research project, not a peer-reviewed publication
or a production financial fraud detection service.
