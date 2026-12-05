"""Frozen final evaluation: development fitting is separate from test scoring."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from .preprocessing import build_preprocessor
from .feature_selection import select_subsets
from .models import build_model
from .thresholds import CONFIGS, choose_thresholds, inner_scores, COST_RATIOS
from .evaluation import evaluate
import pandas as pd

POLICIES = {'t1': ('default','precision_90','cost_50'), 't2': ('default','cost_100'), 't5': ('max_f1','cost_10')}


def fit_artifact(X,y,config):
    name,sampling,fs=CONFIGS[config]
    if sampling != 'unsampled': raise ValueError('Not a frozen finalist')
    pre=build_preprocessor()
    a=pd.DataFrame(pre.fit_transform(X),columns=pre.get_feature_names_out(),index=X.index)
    features=select_subsets(X,y,a,[fs])[0][fs]
    model=build_model(name)
    model.fit(a[features].to_numpy(),y)
    return dict(preprocessor=pre,features=features,model=model)


def predict(artifact,X):
    pre=artifact['preprocessor']; model=artifact['model']
    a=pd.DataFrame(pre.transform(X),columns=pre.get_feature_names_out(),index=X.index)
    return model.predict_proba(a[artifact['features']].to_numpy())[:,list(model.classes_).index(1)]


def freeze_thresholds(X,y,config):
    scores=inner_scores(X,y,config,inner_folds=5)
    choices=choose_thresholds(y,scores)
    return {p:choices[p] for p in POLICIES[config]}


def bootstrap_intervals(y,scores,policies,n=1000,seed=42):
    """Stratified percentile bootstrap, conditional on fitted model and class counts.
    Same seed gives paired row resamples across finalists. No refitting or tuning.
    """
    y=np.asarray(y); scores=np.asarray(scores,dtype=float)
    pos=np.flatnonzero(y==1); neg=np.flatnonzero(y==0)
    if not len(pos) or not len(neg) or n<1: raise ValueError('Both classes and positive repetitions required')
    rng=np.random.default_rng(seed)
    vals={p:[] for p,t in policies.items() if t is not None}; ranking=[]
    for _ in range(n):
        idx=np.r_[rng.choice(pos,len(pos)),rng.choice(neg,len(neg))]
        yy,ss=y[idx],scores[idx]
        ranking.append([average_precision_score(yy,ss),roc_auc_score(yy,ss)])
        for p in vals:
            pred=ss>=policies[p]; tp=int(np.sum(pred & (yy==1))); fp=int(pred.sum())-tp
            fn=len(pos)-tp; tn=len(neg)-fp
            den=np.sqrt(float(tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
            vals[p].append([tp/(tp+fp) if tp+fp else 0.,tp/len(pos),2*tp/(2*tp+fp+fn),(tp*tn-fp*fn)/den if den else 0.])
    rows=[]
    for p,arr,keys in [('ranking',ranking,['average_precision','roc_auc'])]+[(p,a,['precision','recall','f1','mcc']) for p,a in vals.items()]:
        lo,hi=np.quantile(arr,[.025,.975],axis=0)
        rows.extend(dict(policy=p,metric=k,lower=float(l),upper=float(h),repetitions=n) for k,l,h in zip(keys,lo,hi))
    return rows
