# Leakage-aware credit card fraud detection: a controlled study of sampling, feature selection and decision thresholds

**Laith Kallab — Independent extension of collaborative undergraduate research**  
December 2026 · Technical manuscript, not peer reviewed

## Abstract

Highly imbalanced card transaction classification requires evaluation beyond accuracy and careful separation of training, model selection and test observations. This independent study revisits a collaborative undergraduate investigation whose recovered notebooks exposed feature-selection and preprocessing leakage and cross-environment reproducibility differences. Using 283,726 deduplicated transactions, five controlled development experiments compare classifiers, resampling, mutual information (MI), recursive elimination, subset stability and nested decision-threshold selection. Unsampled XGBoost achieved development AP 0.8298; top-eight MI KNN retained a stable subset across 15 training partitions and improved development F1 from 0.8263 to 0.8464 while reducing observed batch inference time by about 87%. Threshold optimization improved hybrid XGBoost F1 from 0.4659 to 0.8337. A frozen three-model, seven-policy test evaluation on 56,746 transactions (95 fraud) yielded primary XGBoost precision 0.9571, recall 0.7053 and F1 0.8121. MI-reduced XGBoost achieved the highest observed test AP (0.7968). Findings support controlled assessment of ranking, feature reduction and operational trade-offs; retrospective data, small positive test count and conditional uncertainty limit generalization.

## 1. Introduction

Fraud detection is a rare-event classification problem. When legitimate transactions dominate, high accuracy can conceal failure to detect fraud; operational false alerts and missed fraud are distinct costs. This study asks whether improvements attributed to sampling or feature selection survive corrected validation boundaries, whether subsets remain stable, and whether threshold selection can recover useful operating points without retraining. The original collaborative investigation is treated as historical context, not as solely authored independent work. The current work is a separate methodological extension, not an exact reconstruction of the missing final academic paper.

## 2. Data and experimental methods

The benchmark consists of anonymized September 2013 card transactions with Time, Amount, 28 PCA-derived variables and Class. Exact duplicate removal leaves 283,726 rows and 473 fraud cases; deduplication may remove legitimate repeated observations. A fixed stratified 80/20 split reserves 56,746 transactions. All independent development transformations and selection steps are fitted on training partitions. E1 compares majority, logistic regression, LinearSVC, XGBoost and KNN. E2 compares unchanged training, random undersampling and SMOTE followed by undersampling. E3 compares all 30 predictors, top-eight MI, MI threshold .001 and nested XGBoost-importance recursive elimination using accuracy or AP. E4 repeats feature selection across three outer partition seeds. E5 evaluates nine decision policies on six configurations, with thresholds derived from inner OOF scores and assessed on outer folds. Exact score search preserves ties and considers infeasibility. The final protocol freezes T1 full XGBoost, T2 MI XGBoost and T5 eight-feature KNN, with seven operating policies. Final thresholds are estimated from five-fold development OOF scores, then models refit on all development data. The reserved set is evaluated once, using SHA-256 integrity checks and an exclusive execution guard. See methodology and architecture documents for exact settings.

## 3. Results

### 3.1 Historical reproducibility

The original saved first notebook selected eight features; re-execution selected 20. Its unsampled confusion matrix remained identical, while hybrid false alerts declined from 175 to 65. The second notebook's three selected subset sizes changed from 14/15/23 to 22/11/19. These differences do not isolate estimator randomness because the original package versions were unavailable. Full-data preprocessing/selection and sampling-before-CV in the recovered workflows motivate corrected training boundaries.

### 3.2 Development experiments

| model    |   average_precision_mean |   f1_mean |   recall_mean |   precision_mean |
|:---------|-------------------------:|----------:|--------------:|-----------------:|
| xgboost  |                   0.8298 |    0.8455 |        0.7724 |           0.9378 |
| svm      |                   0.7631 |    0.7048 |        0.5925 |           0.8768 |
| logistic |                   0.7551 |    0.7168 |        0.6136 |           0.8688 |
| majority |                   0.0017 |    0.0000 |        0.0000 |           0.0000 |
| knn      |                   0.7977 |    0.8263 |        0.7593 |           0.9115 |

All four trainable models experienced reduced AP and default F1 after resampling while recall increased. Resampling therefore changes both ranking and the operating score distribution. Top-eight MI KNN improved AP to .8128 and F1 to .8464; its 73.3% reduction in dimensionality accompanied an approximately 7.6-fold batch inference speedup. The same eight predictors were retained in all 15 partitions. Recursive elimination did not show consistent superiority for either inner metric. Nested threshold selection recovered much of the resampled XGBoost F1 loss; KNN's uniform seven-neighbor score grid forced all-positive prediction to meet the 90% recall objective. Only 55/90 outer constrained evaluations attained their requested thresholds, illustrating limited transfer of inner constraints.

### 3.3 Frozen held-out evaluation

| configuration   | policy       |   tp |   fp |   fn |   precision |   recall |     f1 |   average_precision |
|:----------------|:-------------|-----:|-----:|-----:|------------:|---------:|-------:|--------------------:|
| t1              | default      |   67 |    3 |   28 |      0.9571 |   0.7053 | 0.8121 |              0.7739 |
| t1              | precision_90 |   70 |    4 |   25 |      0.9459 |   0.7368 | 0.8284 |              0.7739 |
| t1              | cost_50      |   79 |   76 |   16 |      0.5097 |   0.8316 | 0.6320 |              0.7739 |
| t2              | default      |   68 |    4 |   27 |      0.9444 |   0.7158 | 0.8144 |              0.7968 |
| t2              | cost_100     |   80 |  178 |   15 |      0.3101 |   0.8421 | 0.4533 |              0.7968 |
| t5              | max_f1       |   71 |    6 |   24 |      0.9221 |   0.7474 | 0.8256 |              0.7645 |
| t5              | cost_10      |   71 |   10 |   24 |      0.8765 |   0.7474 | 0.8068 |              0.7645 |

The primary T1 model produces only three false alerts but misses 28 fraud cases. Its preselected precision-oriented threshold detects three additional cases with one extra false alert. T2 retains 22 predictors and produces the highest observed AP and ROC-AUC. Its AP interval [.7195,.8668] overlaps T1 [.6867,.8583] and T5 [.6815,.8474]; no statistical superiority is established. T1 cost_50 achieves the lowest observed hypothetical costs at all three tested ratios; 876 units at 50:1 compared with 1,403 for default. These are not actual financial savings. Batch inference on 56,746 rows took approximately 30.35 ms for T1, 26.27 ms for T2 and 2.58 s for T5. The primary remains T1 default regardless of retrospective policy rankings.

## 4. Discussion

Sampling alone does not establish an improved fraud detector. Comparing AP independently of thresholds reveals ranking losses that recall improvements can hide. Conversely, resampled models' poor default F1 is partly an operating-point issue, as nested optimization demonstrates. Distance-based KNN is especially sensitive to redundant predictors, though automatic search algorithm changes may contribute to observed timing improvements. Its discrete score grid limits high-recall flexibility. Stable feature identity is useful for reproducibility but cannot supply semantic meaning to anonymized PCA coordinates. Cost-sensitive objectives make trade-offs explicit rather than assuming a universal optimal threshold. The study evaluates a limited family of models, sampling ratios and feature budgets; no global optimality or production readiness is claimed.

## 5. Limitations and future work

This is a retrospective random split of a previously studied historical dataset, not prospective validation. Transaction dependence, potential duplicates, distribution shift, anonymization and only 95 positive test observations limit inference. Stratified bootstrap intervals condition on fitted models and class distribution; they do not reflect training or temporal variability. Scores are not necessarily calibrated, and hypothetical costs do not represent bank operations. Future work should use independent or chronological data, explicit calibration assessment, repeated paired comparisons, realistic cost and alert-capacity constraints and deployment benchmarks. These are future investigations, not reasons to retune the reserved test set.

## 6. Conclusion

A controlled leakage-aware framework provides a more informative assessment than accuracy or default-threshold comparisons alone. Unsampled XGBoost is a strong simple reference; MI feature reduction preserves competitive performance and improves KNN efficiency; threshold adaptation exposes meaningful detection/false-alert trade-offs. The independent extension contributes reproducible software, nested experimentation, stability measures and frozen evaluation with uncertainty estimates. Findings are specific to the benchmark and tested settings.

## References and evidence

The recovered draft identifies the following relevant prior work; bibliographic details should be checked before formal submission. The manuscript is not a systematic literature review.

1. Dal Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015). Calibrating Probability with Undersampling for Unbalanced Classification. IEEE Symposium on Computational Intelligence and Data Mining.
2. Priscilla, C., & Prabha, D. P. (2021). A two-phase feature selection technique using mutual information and XGB-RFE for credit card fraud detection. International Journal of Advanced Technology and Engineering Exploration. DOI: 10.19101/IJATEE.2021.874615.
3. Internal evidence: historical saved and re-executed notebooks; E1–E5 aggregate CSVs; frozen V5 protocol, preparation manifest, test metrics, bootstrap intervals and completion record. See `06-evidence-index.md` for verification scope.

**Acknowledgment:** The recovered undergraduate research was collaborative. Individual contributions and coauthor names were not established in the available record; the present independent extension is distinct. Confirm attribution and redistribution permissions before public release.
