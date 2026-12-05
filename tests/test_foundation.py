import hashlib
import numpy as np
import pandas as pd
import pytest
from src.config import FEATURES
from src.data import load_data, split_data, development_cv
from src.preprocessing import build_preprocessor
from src.evaluation import evaluate

@pytest.fixture
def sample():
    rng = np.random.default_rng(42)
    df = pd.DataFrame(rng.normal(size=(100, 30)), columns=FEATURES)
    df[['Time','Amount']] = df[['Time','Amount']].abs()
    df['Class'] = [0]*80+[1]*20
    return df

def test_load(tmp_path, sample):
    p = tmp_path/'data.csv'
    pd.concat([sample, sample.iloc[:1]]).to_csv(p,index=False)
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    assert len(load_data(p,digest)) == 100
    with pytest.raises(ValueError, match='checksum'):
        load_data(p,'0'*64)

def test_split(sample):
    a,b,c,d = split_data(sample)
    assert len(a)==80 and len(b)==20
    assert set(a.index).isdisjoint(b.index)
    assert c.sum()==16 and d.sum()==4
    assert a.equals(split_data(sample)[0])
    for train,val in development_cv().split(a,c):
        assert not set(train)&set(val)
        assert set(c.iloc[val]) == {0,1}

def test_preprocessing_training_only(sample):
    a,b,_,_ = split_data(sample)
    pre = build_preprocessor().fit(a)
    assert pre.named_transformers_['time'].mean_[0] == pytest.approx(a.Time.mean())
    scale = pre.named_transformers_['amount'].named_steps['scale']
    assert scale.mean_[0] == pytest.approx(np.log1p(a.Amount).mean())
    before = scale.mean_.copy()
    b = b.copy(); b['Amount'] = 1e9
    assert pre.transform(b).shape == (20,30)
    np.testing.assert_array_equal(before,scale.mean_)

def test_metrics():
    result = evaluate([0,0,1,1],[0.1,0.8,0.9,0.2])
    assert [result[k] for k in ('tn','fp','fn','tp')] == [1,1,1,1]
    assert result['f1']==pytest.approx(.5)
    assert result['mcc']==pytest.approx(0)

def test_majority_baseline():
    r = evaluate([0,0,0,1],[0,0,0,0])
    assert r['accuracy']==.75 and r['recall']==0 and r['average_precision']==.25

def test_invalid_metrics():
    with pytest.raises(ValueError): evaluate([0,1],[0,np.nan])
