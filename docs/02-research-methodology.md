# Independent research methodology

## Research question and dataset

How do training-only feature selection, imbalance handling and operating thresholds affect ranking quality, minority-class detection, computational cost and robustness of feature selection? The study uses the anonymized European card transaction benchmark (September 2013), 30 predictors (Time, Amount, V1–V28) and binary Class. Original file SHA-256: `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`. After exact-row deduplication, fraud prevalence is 473/283726 (0.1667%). Duplicate records might represent distinct transactions; identifiers are unavailable, so deduplication is an explicit assumption.

## Experimental boundaries

Stratified 80/20 split, seed 42: development 226,980 (378 fraud), test 56,746 (95 fraud). Five stratified shuffled development folds, seed 42, each 45,396 validation rows. Each training fold has 181,584 rows. Time is standardized, Amount log1p-transformed then standardized, V1–V28 passed through. Fit transformations only inside the corresponding training partition. The output feature order is Time, Amount, V1–V28. The historical study already examined this dataset; the reserved split is internal retrospective validation, not an untouched external population.

## E1 and E2: controls

E1 evaluates majority (most frequent), logistic regression (C=1, max_iter=2000), XGBoost (100 trees, depth 4, learning rate .1, hist, no added class weighting, subsample and column sample 1, seed 42, two jobs), LinearSVC (C=1, dual=False, max_iter=10000) and KNN (k=7, Manhattan, uniform weights, two jobs). LinearSVC is an independent reconstruction, not an exact historical SVM replication. E2 repeats the four trainable models on unchanged folds with no sampling, random undersampling to 1:1, and hybrid SMOTE .2 then undersampling .5. Ratios denote minority/majority counts, not shares of all observations. Fit resampling only on transformed training data. Default threshold .5 for probability scores and 0 for SVM decision scores.

## E3: selection

FS0: all predictors. FS1: top eight MI. FS2: MI > .001. FS3/FS4: MI filter then XGBoost-importance recursive elimination, with inner accuracy/AP respectively. The wrapper uses three-fold inner CV and a budget grid of 4, 8, 12, 16, 20 and all MI candidates (capped by available features). Fit MI and preprocessing in each inner training fold, evaluate budgets on inner validation, refit chosen budget on outer training. Ties favor smaller mean subsets. This is a budget-grid adaptation of RFECV, not literal sklearn RFECV. XGBoost and KNN share selected subsets, testing wrapper transfer rather than KNN-specific wrapper optimization. Both models use unsampled data, fixed parameters. E4 repeats selection only with outer partition seeds 42,43,44, keeping MI, model and inner seeds 42. Feature frequency = selected folds / total folds; Jaccard = intersection / union. Overlapping folds are not independent observations; higher subset sizes may inflate similarity.

## E5: thresholds and economic objectives

Six configurations: T1 full XGB, T2 MI XGB, T3 accuracy-wrapper XGB, T4 hybrid full XGB, T5 top-eight KNN, T6 undersampled full XGB. Within each outer training fold, three-fold inner OOF scores determine thresholds; every fit repeats its own transformations, selection and sampling. T3 nests another three-fold wrapper search. Refit on full outer training and apply frozen fold thresholds to outer validation. Candidate thresholds are exact unique scores plus a no-alert sentinel; classify score >= threshold, preserve ties. Objectives: default, max F1, max MCC, maximum precision subject to recall >= .85 or .90, maximum recall subject to precision >= .90, and cost minimization FN*r + FP for r=10,50,100. Precision constraints exclude zero-TP policies. Infeasible policies are explicit. Ties prefer the secondary objective (precision for F1/MCC, recall for recall constraints, precision for precision constraints, fewer FP for cost), then higher threshold. Constraints are assessed independently on outer folds. Scores need not be calibrated; pooled inner scores assume comparability across fits.

## Final protocol

Before held-out prediction, freeze T1 as primary (default .5), plus T1 precision_90 and cost_50; T2 default and cost_100; T5 max_f1 and cost_10. Generate five-fold development OOF scores and optimize these policies; do not average previous fold thresholds. Refit three models on complete development set and save manifest and artifacts. Verify source, dataset, environment and artifact hashes; create exclusive test-start lock before inference. Evaluate only the frozen policies, once; do not select a new primary based on test results. Bootstrap 1,000 stratified draws (seed 42), percentile 95% intervals for AP, ROC-AUC, precision, recall, F1 and MCC. Intervals condition on fitted models and observed prevalence, not training variability or drift.

## Metrics

Primary ranking metric AP is the recall-weighted sum of precision increments, not trapezoidal PR-AUC. ROC-AUC measures ranking across classes. Precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN); MCC = (TP*TN-FP*FN)/sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN)); balanced accuracy is mean recall and specificity. Accuracy is secondary because the majority-only classifier achieves approximately 99.83%. CV tables use unweighted fold means and sample standard deviations; pooled counts are summed separately, not used to reconstruct mean nonlinear metrics. Costs are hypothetical units, not monetary savings. Single-machine batch timings are descriptive and include different stages depending on experiment. No production deployment or prospective validation is claimed.
