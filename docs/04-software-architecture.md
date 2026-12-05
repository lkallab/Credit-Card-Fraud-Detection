# Software architecture and reproducibility

## Design

The independent Python implementation is a modular offline research pipeline, not a deployed fraud service. Configuration and data loading establish the immutable dataset hash and split. Preprocessing and samplers are training-only components. Model factories provide fixed estimators; evaluation centralizes metric calculation; feature selection and threshold modules implement nested fitting and operating objectives. Script runners orchestrate experiments and persist timestamped results. Final preparation and evaluation are deliberately separate commands.

| Module | Responsibility |
|---|---|
| `src/config.py` | Dataset location, SHA-256, predictor list, split and CV seeds |
| `src/data.py` | Checksum/schema/finite-value checks, deduplication, stratified splits |
| `src/preprocessing.py` | ColumnTransformer with Time and Amount transformations |
| `src/sampling.py` | Training-only no-sample, RUS and SMOTE/RUS |
| `src/models.py` | Fixed estimator factories |
| `src/evaluation.py` | Binary metrics and input validation |
| `src/experiments.py` | E1/E2 fit/score/measure loop |
| `src/feature_selection.py` | MI, budget-grid recursive elimination, Jaccard/frequency |
| `src/thresholds.py` | Exact score search, nested OOF predictions and policy selection |
| `src/final_evaluation.py` | Fit artifacts, freeze policies, predict and bootstrap |
| `scripts/run_final_evaluation.py` | Two-stage runner, manifest hashes, exclusive lock |

## Flow

```mermaid
flowchart TD
  A[Validate and deduplicate dataset] --> B[Stratified development/test split]
  B --> C[Development CV E1-E5]
  C --> D[Freeze finalists and policies]
  D --> E[Development OOF threshold fitting]
  E --> F[Refit development models and hash artifacts]
  B --> G[Reserved test partition]
  F --> H[Verify hashes and create exclusive lock]
  G --> H
  H --> I[Predict once and report metrics and intervals]
```

## Execution environment

Recorded final environment: Python 3.13.1, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, imbalanced-learn 0.14.2, XGBoost 3.4.1, joblib 1.6.0. These are recorded versions, not a complete dependency lock; preserve the local requirements-lock.txt. Exact historical dependencies are unavailable. The final suite contains 38 tests; the supplied local logs verify 32 passed before V5, and V5 execution completed, but the local 38-test output was not supplied. Do not claim a fresh 38-test pass in this documentation step.

## Local execution

Use a separate workspace and Python virtual environment. The existing config expects `creditcard.csv` in a sibling folder named `Credit Card fraurd findings` (original spelling). Verify dataset rights and exact checksum; do not redistribute data. Run from research root:

```powershell
python -m pytest .\tests -v
python -m scripts.check_foundation
python -m scripts.run_experiments --stage baseline
python -m scripts.run_experiments --stage sampling
python -m scripts.run_feature_selection
python -m scripts.run_feature_selection --selection-only --cv-seeds 42 43 44
python -m scripts.run_thresholds --configs t1 t2 t4 t6
python -m scripts.run_thresholds --configs t5
python -m scripts.run_thresholds --configs t3
```

For a fresh reproduction workspace only, prepare with `python -m scripts.run_final_evaluation prepare`, inspect the frozen manifests, then evaluate once with `python -m scripts.run_final_evaluation evaluate --confirm-frozen`. Do not run these commands again in the completed original workspace. A source/path adaptation may change source hashes; preserve original protocol and record changes in a new reproduction. The guard is an accidental-rerun safeguard, not tamper-proof security. A failed locked run requires investigation, not lock deletion. Only load trusted joblib artifacts. KNN retains actual training rows; keep all fitted artifacts private.

## Publication boundary

Publish independent code, synthetic tests, methods and aggregate results only after reviewing provenance and rights. Exclude original collaborative notebooks/report, raw dataset, executed historical notebooks, model artifacts, per-transaction scores and exact score-threshold curves (which may reveal individual score values). Coarsened plots may be prepared separately. Remove private paths and personal data from manifests and logs before publishing. No license is selected on the author's behalf. The final evaluation's original manifest should remain private or be included only after privacy review. Public reproduction instructions should distinguish original frozen evidence from a new reproduction.
