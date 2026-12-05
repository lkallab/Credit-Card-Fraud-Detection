import numpy as np
import pandas as pd
import pytest
from src.config import FEATURES
from src.evaluation import evaluate
from src.thresholds import threshold_curve,choose_thresholds,inner_scores,evaluate_fold


def test_exact_curve_ties():
    y=[0,1,0,1,0];s=[.1,.7,.7,.8,.2]
    c=threshold_curve(y,s)
    assert len(c)==5
    for r in c.itertuples():
        m=evaluate(y,s,r.threshold)
        for k in ['tp','fp','tn','fn','f1','mcc','precision','recall']:
            assert getattr(r,k)==pytest.approx(m[k])


def test_infeasible_precision():
    assert choose_thresholds([0,1,0,1],[.8,.7,.6,.5])['precision_90'] is None


def test_cost_and_constraints():
    y=[0,0,1,1];s=[.1,.6,.7,.9]; c=threshold_curve(y,s);t=choose_thresholds(y,s)
    assert evaluate(y,s,t['max_f1'])['f1']==1
    assert evaluate(y,s,t['recall_90'])['recall']>=.9
    for ratio in [10,50,100]:
        m=evaluate(y,s,t[f'cost_{ratio}']);assert ratio*m['fn']+m['fp']==min(ratio*c.fn+c.fp)


def test_invalid_scores():
    with pytest.raises(ValueError):threshold_curve([0,1],[0,np.nan])


def fixture_data():
    rng=np.random.default_rng(42); X=pd.DataFrame(rng.normal(size=(150,30)),columns=FEATURES);X[['Time','Amount']]=X[['Time','Amount']].abs();y=pd.Series(np.tile([0,0,1],50));return X,y


def test_inner_oof():
    X,y=fixture_data();s=inner_scores(X,y,'t1');assert len(s)==len(y) and np.isfinite(s).all()


def test_outer_isolation():
    X,y=fixture_data();tr=np.arange(120);va=np.arange(120,150)
    a=evaluate_fold(X,y,tr,va,'t1',1);X.loc[va,'Amount']+=1000
    b=evaluate_fold(X,y,tr,va,'t1',1)
    assert [(r['objective'],r.get('threshold'),r['features']) for r in a]==[(r['objective'],r.get('threshold'),r['features']) for r in b]

@pytest.mark.parametrize('config',['t2','t3','t4','t5','t6'])
def test_other_configurations(config):
    from src.thresholds import fit_scores
    rng=np.random.default_rng(7); X=pd.DataFrame(rng.normal(size=(300,30)),columns=FEATURES)
    X[['Time','Amount']]=X[['Time','Amount']].abs()
    y=pd.Series(np.zeros(300,dtype=int));y.iloc[::10]=1
    X['V4']+=y*4
    s,f=fit_scores(X.iloc[:240],y.iloc[:240],X.iloc[240:],config)
    assert len(s)==60 and np.isfinite(s).all() and 0<len(f)<=30
