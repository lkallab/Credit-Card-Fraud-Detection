import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score)


def evaluate(y_true, scores, threshold=0.5):
    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=float)
    if y.ndim != 1 or s.ndim != 1 or y.shape != s.shape or set(np.unique(y)) != {0, 1}:
        raise ValueError('Expected aligned one-dimensional scores and both binary labels')
    if not np.isfinite(s).all() or not np.isfinite(threshold):
        raise ValueError('Non-finite score or threshold')
    pred = (s >= threshold).astype(int)
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    return dict(threshold=float(threshold), tn=tn, fp=fp, fn=fn, tp=tp,
        accuracy=float(accuracy_score(y, pred)), precision=float(precision_score(y, pred, zero_division=0)),
        recall=float(recall_score(y, pred)), f1=float(f1_score(y, pred, zero_division=0)),
        mcc=float(matthews_corrcoef(y, pred)), balanced_accuracy=float(balanced_accuracy_score(y, pred)),
        specificity=tn/(tn+fp), roc_auc=float(roc_auc_score(y, s)),
        average_precision=float(average_precision_score(y, s)))
