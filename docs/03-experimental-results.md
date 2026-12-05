# Experimental results and statistical analysis

All tables below derive from uploaded CSV/JSON outputs; rounding is for display. The development and test experiments answer different questions and must not be pooled. No new model training or scoring was performed for this document.

## E1 — Baselines (five folds)

| model    | sampling   |   average_precision_mean |   average_precision_std |   f1_mean |   recall_mean |   precision_mean |   roc_auc_mean |   mcc_mean |
|:---------|:-----------|-------------------------:|------------------------:|----------:|--------------:|-----------------:|---------------:|-----------:|
| xgboost  | unsampled  |                   0.8298 |                  0.0292 |    0.8455 |        0.7724 |           0.9378 |         0.9842 |     0.8500 |
| svm      | unsampled  |                   0.7631 |                  0.0418 |    0.7048 |        0.5925 |           0.8768 |         0.9642 |     0.7191 |
| logistic | unsampled  |                   0.7551 |                  0.0347 |    0.7168 |        0.6136 |           0.8688 |         0.9775 |     0.7285 |
| majority | unsampled  |                   0.0017 |                  0.0000 |    0.0000 |        0.0000 |           0.0000 |         0.5000 |     0.0000 |
| knn      | unsampled  |                   0.7977 |                  0.0655 |    0.8263 |        0.7593 |           0.9115 |         0.9231 |     0.8306 |

XGBoost leads AP and F1. KNN is competitive but much slower at inference; its fold 3 AP drops to .6810. No formal paired superiority test was performed.

## E2 — Sampling (five folds per configuration)

| model    | sampling     |   average_precision_mean |   average_precision_std |   f1_mean |   recall_mean |   precision_mean |   roc_auc_mean |   mcc_mean |
|:---------|:-------------|-------------------------:|------------------------:|----------:|--------------:|-----------------:|---------------:|-----------:|
| xgboost  | unsampled    |                   0.8298 |                  0.0292 |    0.8455 |        0.7724 |           0.9378 |         0.9842 |     0.8500 |
| xgboost  | hybrid       |                   0.7928 |                  0.0472 |    0.4659 |        0.8624 |           0.3199 |         0.9809 |     0.5236 |
| svm      | unsampled    |                   0.7631 |                  0.0418 |    0.7048 |        0.5925 |           0.8768 |         0.9642 |     0.7191 |
| logistic | unsampled    |                   0.7551 |                  0.0347 |    0.7168 |        0.6136 |           0.8688 |         0.9775 |     0.7285 |
| logistic | hybrid       |                   0.7405 |                  0.0257 |    0.1970 |        0.8941 |           0.1110 |         0.9798 |     0.3117 |
| svm      | hybrid       |                   0.7395 |                  0.0259 |    0.2344 |        0.8809 |           0.1356 |         0.9803 |     0.3425 |
| xgboost  | undersampled |                   0.7299 |                  0.1048 |    0.0882 |        0.9100 |           0.0464 |         0.9810 |     0.2013 |
| logistic | undersampled |                   0.6031 |                  0.1322 |    0.0827 |        0.9126 |           0.0433 |         0.9805 |     0.1943 |
| svm      | undersampled |                   0.5719 |                  0.1839 |    0.0840 |        0.9126 |           0.0441 |         0.9808 |     0.1957 |
| knn      | unsampled    |                   0.7977 |                  0.0655 |    0.8263 |        0.7593 |           0.9115 |         0.9231 |     0.8306 |
| knn      | hybrid       |                   0.5424 |                  0.0217 |    0.4122 |        0.8545 |           0.2719 |         0.9329 |     0.4804 |
| knn      | undersampled |                   0.4385 |                  0.1185 |    0.1874 |        0.8783 |           0.1050 |         0.9736 |     0.3008 |

All four models lose AP and default-threshold F1 under resampling but gain recall. This finding is configuration-specific; it does not establish universal inferiority of resampling. E5 demonstrates the importance of threshold choice.

## E3 — Feature selection

| model   | configuration   |   n_features_mean |   average_precision_mean |   f1_mean |
|:--------|:----------------|------------------:|-------------------------:|----------:|
| knn     | fs0             |           30.0000 |                   0.7977 |    0.8263 |
| knn     | fs1             |            8.0000 |                   0.8128 |    0.8464 |
| knn     | fs2             |           21.4000 |                   0.8084 |    0.8293 |
| knn     | fs3             |           16.8000 |                   0.8113 |    0.8369 |
| knn     | fs4             |           19.0000 |                   0.8142 |    0.8362 |
| xgboost | fs0             |           30.0000 |                   0.8298 |    0.8455 |
| xgboost | fs1             |            8.0000 |                   0.7848 |    0.8109 |
| xgboost | fs2             |           21.4000 |                   0.8306 |    0.8429 |
| xgboost | fs3             |           16.8000 |                   0.8299 |    0.8487 |
| xgboost | fs4             |           19.0000 |                   0.8272 |    0.8456 |

| model   | configuration   |   tp |   fp |   fn |     tn |
|:--------|:----------------|-----:|-----:|-----:|-------:|
| knn     | fs0             |  287 |   28 |   91 | 226574 |
| knn     | fs1             |  297 |   26 |   81 | 226576 |
| knn     | fs2             |  290 |   30 |   88 | 226572 |
| knn     | fs3             |  293 |   28 |   85 | 226574 |
| knn     | fs4             |  292 |   27 |   86 | 226575 |
| xgboost | fs0             |  292 |   20 |   86 | 226582 |
| xgboost | fs1             |  290 |   46 |   88 | 226556 |
| xgboost | fs2             |  292 |   22 |   86 | 226580 |
| xgboost | fs3             |  295 |   21 |   83 | 226581 |
| xgboost | fs4             |  293 |   21 |   85 | 226581 |

| model   | configuration   |   fit_seconds |   predict_seconds |
|:--------|:----------------|--------------:|------------------:|
| knn     | fs0             |        0.0180 |           14.3030 |
| knn     | fs1             |        0.1530 |            1.8797 |
| knn     | fs2             |        0.0215 |           11.1634 |
| knn     | fs3             |        0.0549 |            9.4301 |
| knn     | fs4             |        0.0586 |            9.8324 |
| xgboost | fs0             |        0.7947 |            0.0162 |
| xgboost | fs1             |        0.3374 |            0.0147 |
| xgboost | fs2             |        0.6164 |            0.0162 |
| xgboost | fs3             |        0.5328 |            0.0159 |
| xgboost | fs4             |        0.5725 |            0.0162 |

KNN FS1 retains eight predictors and improves mean AP from .797658 to .812801 and F1 from .826332 to .846418. Its observed validation inference is roughly 7.6 times faster; automatic neighbor-search algorithm choice may contribute. XGBoost FS3 retains mean 16.8 predictors (44% reduction) with AP approximately unchanged. AP-based elimination does not consistently outperform accuracy-based elimination. Shared selection overhead is not a standalone FS1 cost.

## E4 — Stability (15 partitions)

| configuration   |   mean |    min |   features_mean |   features_min |   features_max |
|:----------------|-------:|-------:|----------------:|---------------:|---------------:|
| fs0             | 1.0000 | 1.0000 |         30.0000 |             30 |             30 |
| fs1             | 1.0000 | 1.0000 |          8.0000 |              8 |              8 |
| fs2             | 0.9784 | 0.9545 |         21.3333 |             21 |             22 |
| fs3             | 0.8372 | 0.5238 |         19.2000 |             12 |             21 |
| fs4             | 0.8770 | 0.5455 |         19.9333 |             12 |             22 |

FS1 consistently selects V3, V4, V10, V11, V12, V14, V16, V17. All 25 seed-42 subsets match between E3 and E4. FS0 is trivially stable. Pairwise Jaccard comparisons are descriptive because folds overlap; they are not independent replicates.

## E5 — Nested policy selection

| configuration   | objective    |   folds_feasible |   average_precision_mean |   f1_mean |   mcc_mean |   precision_mean |   recall_mean |   tp_sum |   fp_sum |   fn_sum |   cost_10_sum |   cost_50_sum |   cost_100_sum |
|:----------------|:-------------|-----------------:|-------------------------:|----------:|-----------:|-----------------:|--------------:|---------:|---------:|---------:|--------------:|--------------:|---------------:|
| t1              | cost_10      |                5 |                   0.8298 |    0.7972 |     0.7987 |           0.7820 |        0.8199 |      310 |       92 |       68 |           772 |          3492 |           6892 |
| t1              | cost_100     |                5 |                   0.8298 |    0.5093 |     0.5572 |           0.3696 |        0.8571 |      324 |      602 |       54 |          1142 |          3302 |           6002 |
| t1              | cost_50      |                5 |                   0.8298 |    0.6562 |     0.6747 |           0.5499 |        0.8412 |      318 |      292 |       60 |           892 |          3292 |           6292 |
| t1              | default      |                5 |                   0.8298 |    0.8455 |     0.8500 |           0.9378 |        0.7724 |      292 |       20 |       86 |           880 |          4320 |           8620 |
| t1              | max_f1       |                5 |                   0.8298 |    0.8391 |     0.8436 |           0.9194 |        0.7776 |      294 |       28 |       84 |           868 |          4228 |           8428 |
| t1              | max_mcc      |                5 |                   0.8298 |    0.8413 |     0.8460 |           0.9325 |        0.7697 |      291 |       22 |       87 |           892 |          4372 |           8722 |
| t1              | precision_90 |                5 |                   0.8298 |    0.8491 |     0.8518 |           0.9192 |        0.7909 |      299 |       27 |       79 |           817 |          3977 |           7927 |
| t1              | recall_85    |                5 |                   0.8298 |    0.6601 |     0.6782 |           0.5616 |        0.8359 |      316 |      281 |       62 |           901 |          3381 |           6481 |
| t1              | recall_90    |                5 |                   0.8298 |    0.0880 |     0.1975 |           0.0466 |        0.9127 |      345 |     8544 |       33 |          8874 |         10194 |          11844 |
| t2              | cost_10      |                5 |                   0.8306 |    0.8275 |     0.8277 |           0.8423 |        0.8147 |      308 |       59 |       70 |           759 |          3559 |           7059 |
| t2              | cost_100     |                5 |                   0.8306 |    0.5683 |     0.6052 |           0.4369 |        0.8598 |      325 |      493 |       53 |          1023 |          3143 |           5793 |
| t2              | cost_50      |                5 |                   0.8306 |    0.6594 |     0.6753 |           0.5420 |        0.8438 |      319 |      272 |       59 |           862 |          3222 |           6172 |
| t2              | default      |                5 |                   0.8306 |    0.8429 |     0.8475 |           0.9327 |        0.7723 |      292 |       22 |       86 |           882 |          4322 |           8622 |
| t2              | max_f1       |                5 |                   0.8306 |    0.8441 |     0.8484 |           0.9262 |        0.7803 |      295 |       25 |       83 |           855 |          4175 |           8325 |
| t2              | max_mcc      |                5 |                   0.8306 |    0.8441 |     0.8484 |           0.9262 |        0.7803 |      295 |       25 |       83 |           855 |          4175 |           8325 |
| t2              | precision_90 |                5 |                   0.8306 |    0.8488 |     0.8523 |           0.9215 |        0.7909 |      299 |       27 |       79 |           817 |          3977 |           7927 |
| t2              | recall_85    |                5 |                   0.8306 |    0.7179 |     0.7251 |           0.6417 |        0.8253 |      312 |      181 |       66 |           841 |          3481 |           6781 |
| t2              | recall_90    |                5 |                   0.8306 |    0.1164 |     0.2272 |           0.0633 |        0.9101 |      344 |     7250 |       34 |          7590 |          8950 |          10650 |
| t4              | cost_10      |                5 |                   0.7928 |    0.8014 |     0.8026 |           0.7809 |        0.8280 |      313 |       91 |       65 |           741 |          3341 |           6591 |
| t4              | cost_100     |                5 |                   0.7928 |    0.4619 |     0.5208 |           0.3503 |        0.8598 |      325 |     1087 |       53 |          1617 |          3737 |           6387 |
| t4              | cost_50      |                5 |                   0.7928 |    0.6827 |     0.6976 |           0.5845 |        0.8439 |      319 |      251 |       59 |           841 |          3201 |           6151 |
| t4              | default      |                5 |                   0.7928 |    0.4659 |     0.5236 |           0.3199 |        0.8624 |      326 |      700 |       52 |          1220 |          3300 |           5900 |
| t4              | max_f1       |                5 |                   0.7928 |    0.8337 |     0.8342 |           0.8663 |        0.8042 |      304 |       47 |       74 |           787 |          3747 |           7447 |
| t4              | max_mcc      |                5 |                   0.7928 |    0.8295 |     0.8315 |           0.8876 |        0.7806 |      295 |       37 |       83 |           867 |          4187 |           8337 |
| t4              | precision_90 |                5 |                   0.7928 |    0.7428 |     0.7590 |           0.9062 |        0.6473 |      245 |       27 |      133 |          1357 |          6677 |          13327 |
| t4              | recall_85    |                5 |                   0.7928 |    0.5553 |     0.5947 |           0.4311 |        0.8518 |      322 |      524 |       56 |          1084 |          3324 |           6124 |
| t4              | recall_90    |                5 |                   0.7928 |    0.1179 |     0.2246 |           0.0648 |        0.9047 |      342 |     8209 |       36 |          8569 |         10009 |          11809 |
| t6              | cost_10      |                5 |                   0.7299 |    0.7290 |     0.7367 |           0.7272 |        0.7646 |      289 |      156 |       89 |          1046 |          4606 |           9056 |
| t6              | cost_100     |                5 |                   0.7299 |    0.4502 |     0.5098 |           0.3161 |        0.8518 |      322 |      836 |       56 |          1396 |          3636 |           6436 |
| t6              | cost_50      |                5 |                   0.7299 |    0.5384 |     0.5803 |           0.4383 |        0.8280 |      313 |      643 |       65 |          1293 |          3893 |           7143 |
| t6              | default      |                5 |                   0.7299 |    0.0882 |     0.2013 |           0.0464 |        0.9100 |      344 |     7134 |       34 |          7474 |          8834 |          10534 |
| t6              | max_f1       |                5 |                   0.7299 |    0.7374 |     0.7451 |           0.8432 |        0.6644 |      251 |       49 |      127 |          1319 |          6399 |          12749 |
| t6              | max_mcc      |                5 |                   0.7299 |    0.7188 |     0.7307 |           0.8453 |        0.6433 |      243 |       47 |      135 |          1397 |          6797 |          13547 |
| t6              | precision_90 |                5 |                   0.7299 |    0.1772 |     0.2832 |           0.9205 |        0.1058 |       40 |        8 |      338 |          3388 |         16908 |          33808 |
| t6              | recall_85    |                5 |                   0.7299 |    0.4540 |     0.5132 |           0.3202 |        0.8544 |      323 |      835 |       55 |          1385 |          3585 |           6335 |
| t6              | recall_90    |                5 |                   0.7299 |    0.1319 |     0.2483 |           0.0716 |        0.9048 |      342 |     5013 |       36 |          5373 |          6813 |           8613 |
| t5              | cost_10      |                5 |                   0.8128 |    0.8328 |     0.8332 |           0.8324 |        0.8360 |      316 |       65 |       62 |           685 |          3165 |           6265 |
| t5              | cost_100     |                5 |                   0.8128 |    0.5990 |     0.6263 |           0.4638 |        0.8492 |      321 |      374 |       57 |           944 |          3224 |           6074 |
| t5              | cost_50      |                5 |                   0.8128 |    0.6393 |     0.6618 |           0.5324 |        0.8413 |      318 |      313 |       60 |           913 |          3313 |           6313 |
| t5              | default      |                5 |                   0.8128 |    0.8464 |     0.8495 |           0.9202 |        0.7858 |      297 |       26 |       81 |           836 |          4076 |           8126 |
| t5              | max_f1       |                5 |                   0.8128 |    0.8504 |     0.8527 |           0.9042 |        0.8069 |      305 |       33 |       73 |           763 |          3683 |           7333 |
| t5              | max_mcc      |                5 |                   0.8128 |    0.8503 |     0.8534 |           0.9257 |        0.7884 |      298 |       24 |       80 |           824 |          4024 |           8024 |
| t5              | precision_90 |                5 |                   0.8128 |    0.8332 |     0.8387 |           0.9382 |        0.7513 |      284 |       19 |       94 |           959 |          4719 |           9419 |
| t5              | recall_85    |                5 |                   0.8128 |    0.5169 |     0.5324 |           0.4389 |        0.8623 |      326 |    45556 |       52 |         46076 |         48156 |          50756 |
| t5              | recall_90    |                5 |                   0.8128 |    0.0033 |     0.0000 |           0.0017 |        1.0000 |      378 |   226602 |        0 |        226602 |        226602 |         226602 |
| t3              | cost_10      |                5 |                   0.8299 |    0.8015 |     0.8023 |           0.8008 |        0.8067 |      305 |       78 |       73 |           808 |          3728 |           7378 |
| t3              | cost_100     |                5 |                   0.8299 |    0.5525 |     0.5904 |           0.4164 |        0.8518 |      322 |      496 |       56 |          1056 |          3296 |           6096 |
| t3              | cost_50      |                5 |                   0.8299 |    0.5926 |     0.6204 |           0.4592 |        0.8438 |      319 |      386 |       59 |           976 |          3336 |           6286 |
| t3              | default      |                5 |                   0.8299 |    0.8487 |     0.8532 |           0.9360 |        0.7802 |      295 |       21 |       83 |           851 |          4171 |           8321 |
| t3              | max_f1       |                5 |                   0.8299 |    0.8377 |     0.8421 |           0.9140 |        0.7802 |      295 |       30 |       83 |           860 |          4180 |           8330 |
| t3              | max_mcc      |                5 |                   0.8299 |    0.8377 |     0.8421 |           0.9140 |        0.7802 |      295 |       30 |       83 |           860 |          4180 |           8330 |
| t3              | precision_90 |                5 |                   0.8299 |    0.8436 |     0.8464 |           0.9032 |        0.7961 |      301 |       34 |       77 |           804 |          3884 |           7734 |
| t3              | recall_85    |                5 |                   0.8299 |    0.6786 |     0.6923 |           0.5845 |        0.8306 |      314 |      241 |       64 |           881 |          3441 |           6641 |
| t3              | recall_90    |                5 |                   0.8299 |    0.1123 |     0.2236 |           0.0607 |        0.9127 |      345 |     7353 |       33 |          7683 |          9003 |          10653 |

All 270 policies are feasible on inner scores. Outer constraint attainment is 55/90 across constrained objectives (15/30 recall 85, 21/30 recall 90, 19/30 precision 90). KNN's recall-90 policy flags all 226,980 development transactions. Hybrid XGBoost mean F1 rises from .46593 to .83367 when optimizing F1; undersampled XGBoost rises from .08822 to .73743. These gains correct operating-point mismatch but do not restore lost AP. The lowest retrospective development costs across all 54 policies are T5 cost_10 at 685 (10:1), T2 cost_100 at 3,143 (50:1) and 5,793 (100:1). Use the exact table above rather than earlier informal cost tables, which contained transcription errors.

## Final held-out results (56,746 transactions; 95 fraud)

| configuration   | policy       |   threshold |   tp |   fp |   fn |    tn |   precision |   recall |     f1 |    mcc |   average_precision |   roc_auc |
|:----------------|:-------------|------------:|-----:|-----:|-----:|------:|------------:|---------:|-------:|-------:|--------------------:|----------:|
| t1              | default      |      0.5000 |   67 |    3 |   28 | 56648 |      0.9571 |   0.7053 | 0.8121 | 0.8214 |              0.7739 |    0.9735 |
| t1              | precision_90 |      0.2467 |   70 |    4 |   25 | 56647 |      0.9459 |   0.7368 | 0.8284 | 0.8346 |              0.7739 |    0.9735 |
| t1              | cost_50      |      0.0194 |   79 |   76 |   16 | 56575 |      0.5097 |   0.8316 | 0.6320 | 0.6503 |              0.7739 |    0.9735 |
| t2              | default      |      0.5000 |   68 |    4 |   27 | 56647 |      0.9444 |   0.7158 | 0.8144 | 0.8220 |              0.7968 |    0.9789 |
| t2              | cost_100     |      0.0101 |   80 |  178 |   15 | 56473 |      0.3101 |   0.8421 | 0.4533 | 0.5098 |              0.7968 |    0.9789 |
| t5              | max_f1       |      0.4286 |   71 |    6 |   24 | 56645 |      0.9221 |   0.7474 | 0.8256 | 0.8299 |              0.7645 |    0.8946 |
| t5              | cost_10      |      0.2857 |   71 |   10 |   24 | 56641 |      0.8765 |   0.7474 | 0.8068 | 0.8091 |              0.7645 |    0.8946 |

| configuration   | policy       |   cost_10 |   cost_50 |   cost_100 |
|:----------------|:-------------|----------:|----------:|-----------:|
| t1              | default      |       283 |      1403 |       2803 |
| t1              | precision_90 |       254 |      1254 |       2504 |
| t1              | cost_50      |       236 |       876 |       1676 |
| t2              | default      |       274 |      1354 |       2704 |
| t2              | cost_100     |       328 |       928 |       1678 |
| t5              | max_f1       |       246 |      1206 |       2406 |
| t5              | cost_10      |       250 |      1210 |       2410 |

T1 default remains the predefined reference: 67/95 detected, three false positives, precision .9571, AP .7739. T1 precision_90 detects three more fraud cases with one additional false alert and meets its precision constraint. T2 has the highest observed AP .7968 and ROC-AUC .9789, not demonstrated statistical superiority. T1 cost_50 has the lowest observed cost at each tested ratio; at 50:1, 876 vs 1,403 for default (37.6% reduction in hypothetical units). This comparison is retrospective and does not alter the primary model.

## Bootstrap intervals (95%, 1,000 stratified replicates)

| configuration   | policy       | metric            |   lower |   upper |   repetitions |
|:----------------|:-------------|:------------------|--------:|--------:|--------------:|
| t1              | ranking      | average_precision |  0.6867 |  0.8583 |          1000 |
| t1              | ranking      | roc_auc           |  0.9554 |  0.9889 |          1000 |
| t1              | default      | precision         |  0.9041 |  1.0000 |          1000 |
| t1              | default      | recall            |  0.6211 |  0.7895 |          1000 |
| t1              | default      | f1                |  0.7421 |  0.8721 |          1000 |
| t1              | default      | mcc               |  0.7563 |  0.8767 |          1000 |
| t1              | precision_90 | precision         |  0.8933 |  0.9867 |          1000 |
| t1              | precision_90 | recall            |  0.6526 |  0.8211 |          1000 |
| t1              | precision_90 | f1                |  0.7625 |  0.8827 |          1000 |
| t1              | precision_90 | mcc               |  0.7722 |  0.8842 |          1000 |
| t1              | cost_50      | precision         |  0.4524 |  0.5790 |          1000 |
| t1              | cost_50      | recall            |  0.7579 |  0.8947 |          1000 |
| t1              | cost_50      | f1                |  0.5747 |  0.6920 |          1000 |
| t1              | cost_50      | mcc               |  0.5915 |  0.7085 |          1000 |
| t2              | ranking      | average_precision |  0.7195 |  0.8668 |          1000 |
| t2              | ranking      | roc_auc           |  0.9640 |  0.9918 |          1000 |
| t2              | default      | precision         |  0.8888 |  0.9865 |          1000 |
| t2              | default      | recall            |  0.6316 |  0.8000 |          1000 |
| t2              | default      | f1                |  0.7485 |  0.8721 |          1000 |
| t2              | default      | mcc               |  0.7586 |  0.8767 |          1000 |
| t2              | cost_100     | precision         |  0.2757 |  0.3486 |          1000 |
| t2              | cost_100     | recall            |  0.7684 |  0.9053 |          1000 |
| t2              | cost_100     | f1                |  0.4087 |  0.4985 |          1000 |
| t2              | cost_100     | mcc               |  0.4659 |  0.5526 |          1000 |
| t5              | ranking      | average_precision |  0.6815 |  0.8474 |          1000 |
| t5              | ranking      | roc_auc           |  0.8524 |  0.9367 |          1000 |
| t5              | max_f1       | precision         |  0.8630 |  0.9733 |          1000 |
| t5              | max_f1       | recall            |  0.6632 |  0.8316 |          1000 |
| t5              | max_f1       | f1                |  0.7547 |  0.8851 |          1000 |
| t5              | max_f1       | mcc               |  0.7630 |  0.8887 |          1000 |
| t5              | cost_10      | precision         |  0.8068 |  0.9391 |          1000 |
| t5              | cost_10      | recall            |  0.6632 |  0.8316 |          1000 |
| t5              | cost_10      | f1                |  0.7368 |  0.8681 |          1000 |
| t5              | cost_10      | mcc               |  0.7407 |  0.8707 |          1000 |

Intervals overlap across leading models; separate marginal intervals are not a formal paired significance test. These intervals are conditional on fitted models and class counts. Small positive sample size, possible transaction dependence and temporal drift limit interpretation.

## Final batch timing

| configuration   |   predict_seconds |   n_features |   transactions_per_second |
|:----------------|------------------:|-------------:|--------------------------:|
| t1              |            0.0303 |           30 |              1869880.1216 |
| t2              |            0.0263 |           22 |              2160205.2625 |
| t5              |            2.5797 |            8 |                21996.8194 |

Times include preprocessing and feature slicing. These are single-run local batch timings, not production-service latency or throughput guarantees.

## Evidence status

Final protocol and model-manifest SHA-256 checks match preparation record; completion JSON confirms seven-policy evaluation on the reserved split. Counts satisfy the known class totals. Original dataset and fitted model bytes were not supplied for this documentation run, so their recorded hashes were not independently recomputed. No new evaluation was performed.
