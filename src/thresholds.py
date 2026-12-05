"""E5: select operating points from training-only out-of-fold scores."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from .config import SEED
from .feature_selection import prepare, select_subsets
from .models import build_model
from .sampling import build_sampler
from .experiments import prediction_scores
from .evaluation import evaluate

CONFIGS = {'t1': ('xgboost','unsampled','fs0'), 't2': ('xgboost','unsampled','fs2'),
           't3': ('xgboost','unsampled','fs3'), 't4': ('xgboost','hybrid','fs0'),
           't5': ('knn','unsampled','fs1'), 't6': ('xgboost','undersampled','fs0')}
COST_RATIOS = (10, 50, 100)


def threshold_curve(y, scores):
    """Exact distinct-score thresholds, including no alerts; ties stay together."""
    y, s = np.asarray(y), np.asarray(scores, dtype=float)
    if y.ndim != 1 or y.shape != s.shape or set(np.unique(y)) != {0,1} or not np.isfinite(s).all():
        raise ValueError('Expected finite aligned scores and both binary classes')
    order = np.argsort(-s, kind='stable')
    y, s = y[order], s[order]
    ends = np.flatnonzero(np.r_[s[:-1] != s[1:], True])
    tp = np.r_[0, np.cumsum(y)[ends]].astype(float)
    fp = np.r_[0, ends+1] - tp
    fn, tn = y.sum()-tp, len(y)-y.sum()-fp
    def div(a,b):
        return np.divide(a,b,out=np.zeros_like(tp),where=b!=0)
    return pd.DataFrame(dict(threshold=np.r_[np.nextafter(s[0],np.inf),s[ends]],
        tp=tp.astype(int),fp=fp.astype(int),fn=fn.astype(int),tn=tn.astype(int),
        precision=div(tp,tp+fp),recall=div(tp,tp+fn),f1=div(2*tp,2*tp+fp+fn),
        mcc=div(tp*tn-fp*fn,np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)))))


def choose_thresholds(y, scores):
    curve = threshold_curve(y,scores)
    result = {'default': .5}
    def pick(name, frame, columns, ascending):
        result[name] = None if frame.empty else float(frame.sort_values(columns+['threshold'],ascending=ascending+[False],kind='stable').iloc[0].threshold)
    pick('max_f1',curve,['f1','precision'],[False,False])
    pick('max_mcc',curve,['mcc','precision'],[False,False])
    for target in (.85,.90):
        pick(f'recall_{int(target*100)}',curve[curve.recall>=target],['precision','recall'],[False,False])
    pick('precision_90',curve[(curve.precision>=.90)&(curve.tp>0)],['recall','precision'],[False,False])
    for ratio in COST_RATIOS:
        pick(f'cost_{ratio}',curve.assign(cost=ratio*curve.fn+curve.fp),['cost','fp'],[True,True])
    return result


def fit_scores(X_train,y_train,X_eval,config):
    name,sampling,fs = CONFIGS[config]
    a,b = prepare(X_train,X_eval)
    subsets,_,_ = select_subsets(X_train,y_train,a,[fs])
    features = subsets[fs]
    a,b = a[features].to_numpy(),b[features].to_numpy()
    sampler = build_sampler(sampling)
    if sampling != 'unsampled':
        a,y_train = sampler.fit_resample(a,y_train)
    model = build_model(name)
    model.fit(a,y_train)
    scores,_ = prediction_scores(model,b)
    return scores,features


def inner_scores(X,y,config,inner_folds=3):
    scores = np.full(len(y),np.nan)
    cv = StratifiedKFold(n_splits=inner_folds,shuffle=True,random_state=SEED)
    for tr,va in cv.split(X,y):
        scores[va],_ = fit_scores(X.iloc[tr],y.iloc[tr],X.iloc[va],config)
    if not np.isfinite(scores).all():
        raise ValueError('Incomplete inner OOF scores')
    return scores


def evaluate_fold(X,y,tr,va,config,fold):
    a,yt = X.iloc[tr],y.iloc[tr]
    inner = inner_scores(a,yt,config)
    thresholds = choose_thresholds(yt,inner)
    scores,features = fit_scores(a,yt,X.iloc[va],config)
    yv = y.iloc[va]
    rows=[]
    for objective,t in thresholds.items():
        row=dict(configuration=config,fold=fold,objective=objective,feasible=t is not None,
                 features=','.join(features),n_features=len(features))
        if t is not None:
            row.update({f'inner_{k}':v for k,v in evaluate(yt,inner,t).items()})
            row.update(evaluate(yv,scores,t))
            for ratio in COST_RATIOS:
                row[f'cost_{ratio}']=ratio*row['fn']+row['fp']
            row['outer_constraint_met'] = (row['recall']>=int(objective[-2:])/100 if objective.startswith('recall_') else row['precision']>=.90 if objective=='precision_90' else None)
        rows.append(row)
    return rows
