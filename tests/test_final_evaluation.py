import numpy as np
import pandas as pd
import pytest
from src.config import FEATURES
from src.final_evaluation import POLICIES,fit_artifact,predict,bootstrap_intervals,freeze_thresholds


def sample():
    rng=np.random.default_rng(42); a=pd.DataFrame(rng.normal(size=(160,30)),columns=FEATURES); a[['Time','Amount']]=a[['Time','Amount']].abs(); y=pd.Series(np.tile([0,0,0,1],40)); a['V1']+=y*3
    return a,y

@pytest.mark.parametrize('config',['t1','t2','t5'])
def test_artifact(config):
    X,y=sample(); a=fit_artifact(X.iloc[:120],y.iloc[:120],config); scores=predict(a,X.iloc[120:]); assert scores.shape==(40,); assert np.isfinite(scores).all(); assert len(a['features'])==(8 if config=='t5' else 30) if config!='t2' else len(a['features'])>0

def test_freeze():
    X,y=sample(); t=freeze_thresholds(X,y,'t1'); assert set(t)==set(POLICIES['t1']); assert t['default']==.5

def test_bootstrap():
    y=np.array([0,0,1,1]); scores=np.array([0,.1,.8,.9]); rows=bootstrap_intervals(y,scores,{'default':.5,'unavailable':None},n=10); assert len(rows)==6; assert all(r['lower']==r['upper']==1 for r in rows)

def test_guard(monkeypatch,tmp_path):
    from scripts import run_final_evaluation as runner
    lock=tmp_path/'test_started.lock'; lock.touch(); monkeypatch.setattr(runner,'GUARD',lock)
    with pytest.raises(RuntimeError,match='already started'): runner.run_test()
