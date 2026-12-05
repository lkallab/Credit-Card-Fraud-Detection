import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold
from src.config import FEATURES
from src import feature_selection as fs
from scripts.run_feature_selection import run_fold

@pytest.fixture
def data():
    rng = np.random.default_rng(42)
    y = pd.Series(np.tile([0,0,0,1], 60))
    X = pd.DataFrame(rng.normal(size=(len(y),30)),columns=FEATURES)
    X[['Time','Amount']] = X[['Time','Amount']].abs()
    X['V14'] = y*4 + rng.normal(size=len(y))*.1
    return X,y


def test_mi_seed_and_top8(data):
    X,y = data
    a,_ = fs.prepare(X,X)
    r = fs.rank_mi(a,y)
    pd.testing.assert_series_equal(r,fs.rank_mi(a,y))
    assert r.index[0]=='V14'
    s,_,_ = fs.select_subsets(X,y,a,['fs0','fs1','fs2'])
    assert len(s['fs0'])==30 and len(s['fs1'])==8
    assert 'V14' in s['fs2']


def test_candidate_threshold():
    assert fs.candidates(pd.Series([.002,.001,0],index=['a','b','c']))==['a']
    with pytest.raises(ValueError): fs.candidates(pd.Series([0.]))


def test_elimination_path(data):
    X,y = data
    a,_ = fs.prepare(X,X)
    path=fs.elimination_path(a,y,list(a.columns)[:10])
    assert len(path[4][0])==4 and len(path[8][0])==8
    assert len(path['all'][0])==10
    assert set(path[4][0]) <= set(path[8][0]) <= set(path['all'][0])


def test_nested_fit_boundaries(data,monkeypatch):
    X,y=data
    seen=[]
    original=fs.rank_mi
    def tracked(a,b,seed=42):
        seen.append(set(a.index))
        assert a.index.equals(b.index)
        return original(a,b,seed)
    monkeypatch.setattr(fs,'rank_mi',tracked)
    winners,rows=fs.nested_budgets(X,y)
    expected=[set(X.iloc[tr].index) for tr,_ in StratifiedKFold(n_splits=3,shuffle=True,random_state=42).split(X,y)]
    assert seen==expected
    assert set(winners)=={'fs3','fs4'} and len(rows)==18
    assert all(0<=r['average_precision']<=1 for r in rows)


def test_outer_validation_isolation(data):
    X,y=data
    tr,va=next(StratifiedKFold(n_splits=3,shuffle=True,random_state=42).split(X,y))
    _,s,_=run_fold(X,y,tr,va,1,42,['fs1','fs3','fs4'],[])
    modified=X.copy(); modified.iloc[va]=modified.iloc[va]*100
    _,t,_=run_fold(modified,y,tr,va,1,42,['fs1','fs3','fs4'],[])
    assert [(r['configuration'],r['features'],r['budget']) for r in s]==[(r['configuration'],r['features'],r['budget']) for r in t]


def test_model_evaluation(data):
    X,y=data
    tr,va=next(StratifiedKFold(n_splits=3,shuffle=True,random_state=42).split(X,y))
    rows, selections, inner=run_fold(X,y,tr,va,1,42,['fs0','fs1'],['xgboost','knn'])
    assert len(rows)==4 and len(selections)==2 and not inner
    assert all(sum(r[k] for k in ['tn','fp','fn','tp'])==len(va) for r in rows)


def test_stability():
    s=pd.DataFrame([dict(configuration='fs1',cv_seed=42,fold=1,features='a,b'),dict(configuration='fs1',cv_seed=43,fold=1,features='b,c')])
    p,f=fs.stability_rows(s,['a','b','c','d'])
    assert p[0]['jaccard']==pytest.approx(1/3)
    assert {r['feature']:r['frequency'] for r in f}=={'a':.5,'b':1,'c':.5,'d':0}
