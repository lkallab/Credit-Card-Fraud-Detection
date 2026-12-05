# E3/E4 — Independent feature selection protocol

Run from the Research root with the existing virtual environment and V1/V2 packages installed.

E3: `python -m scripts.run_feature_selection`

E4 additional partitions: `python -m scripts.run_feature_selection --selection-only --cv-seeds 42 43 44`

The 80/20 split remains fixed (seed 42); no held-out test scoring occurs. E3 uses the same five development folds as E1/E2. Both downstream models use fixed unsampled configurations from V2. FS0 is the control; FS1 uses top 8 MI; FS2 uses MI > .001; FS3 and FS4 use nested recursive elimination with XGBoost as the selector, optimizing inner accuracy or AP respectively. This is a budget-grid adaptation of RFECV, not sklearn RFECV or a literal historical replication. Inner preprocessing and MI are refitted separately on each of three inner training folds. Candidate budgets are 4, 8, 12, 16, 20, and all MI candidates, capped at the available candidate count; eliminate by XGBoost importance from one size to the next. Ties in mean validation score favor fewer mean features. Refit the chosen budget on the outer training fold. Both downstream models share the selected feature subsets, so KNN results measure transfer of the XGBoost-based wrapper, not KNN-specific wrapper optimization. No sampling or threshold tuning in E3. Empty MI candidate sets fail explicitly.

E4 uses selection-only mode and the same development rows but different shuffled outer partitions. Selector/model/inner-CV seeds remain fixed at 42, so this measures partition sensitivity, not isolated estimator randomness. Seed 42 is repeated to permit a same-environment repeatability check against E3. Frequencies and Jaccard pairs are descriptive, not independent statistical observations. FS0 stability of 1 is trivial.

Outputs in timestamped results/independent directories: metadata.json, selected_features.csv, inner_scores.csv, jaccard.csv, feature_frequency.csv, plus fold_metrics.csv and summary.csv for E3. Results saved per completed outer fold. Shared preprocessing and selection times are recorded separately from downstream model fit/predict times; do not compare E3 model-only fit times directly against E1 pipeline fit times. No individual transaction rows or scores are exported. Use full precision CSV values for reporting. The held-out split is internal to the previously explored dataset, not external validation.
