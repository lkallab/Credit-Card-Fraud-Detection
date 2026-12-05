# Evidence index and verification notes

The documentation was generated from the available archived results, not by retraining models. All three result ZIP archives passed CRC checks. Final protocol and frozen model manifest hashes match `prepared.json`; final metrics have seven rows, each with 95 positives and 56,651 negatives. E3 has 50 classifier rows, E4 75 selected subsets, E5 270 policy rows. The original and reproduced notebooks were inspected for saved selected features and confusion matrices. Historical draft-only claims are marked unverified.

## Input archive checksums (private evidence inventory)

| file                 | sha256                                                           |
|:---------------------|:-----------------------------------------------------------------|
| E3-E4-results.zip    | de6b31ded0fe0c912be6a1a40552d7828c4f5e13650c153b090455cf6277c3a9 |
| E5-results.zip       | 29f23ff7c859b3fa4099b1828bcdeb523c0eb93b6cf790680cbc524f59900495 |
| V5-final-results.zip | 03b45a34450248a3185f41a2b1f12a39e4a332a4c28d09c63663d47e51ec6427 |

## Frozen source checks

| source                          | package_bytes_match_frozen_hash   |
|:--------------------------------|:----------------------------------|
| src/__init__.py                 | True                              |
| src/config.py                   | True                              |
| src/data.py                     | True                              |
| src/evaluation.py               | True                              |
| src/experiments.py              | True                              |
| src/feature_selection.py        | True                              |
| src/final_evaluation.py         | True                              |
| src/models.py                   | True                              |
| src/preprocessing.py            | True                              |
| src/sampling.py                 | True                              |
| src/thresholds.py               | True                              |
| scripts/run_final_evaluation.py | True                              |

These checks compare supplied package bytes to the recorded manifest, not the current local workspace. The original CSV and fitted model bytes were not available for direct verification. The local 38-test V5 log was not provided; 32 local tests are verified in the prior terminal output. Final evaluation completion is independently recorded in the supplied result JSON. Earlier narrative tables contained some inaccurate cost totals; `03-experimental-results.md` supersedes those values using the source CSVs. No new training or test predictions were generated.

## Data sources by section

- Historical: recovered `CS4442 PROJECT.docx`, both DataProcessing notebooks, both reproduced notebooks, execution JSONs.
- E1/E2: four uploaded summary/fold_metrics/metadata file sets.
- E3/E4: `E3-E4-results.zip` (summary, fold metrics, subset identities, inner scores, Jaccard and frequency).
- E5: `E5-results.zip` (three run directories; exact policy counts and costs).
- Final: `V5-final-results.zip` (protocol, frozen models, preparation/completion, test metrics, bootstrap intervals, timings, private curve CSVs).
- Implementation: five incremental fraud-research ZIP packages. Existing protocol files describe the intended training boundaries and limitations.

This evidence index is intended for review before public release. No original group material, transaction data, raw score curves or fitted artifacts are included in the documentation ZIP. References copied as bibliographic leads from the recovered report need external verification before formal submission.
