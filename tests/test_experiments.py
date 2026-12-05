import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold
from src.config import FEATURES
from src.sampling import build_sampler
from src.experiments import build_pipeline, prediction_scores, run_configuration
from src.models import MODELS


def sample():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(220, 30)), columns=FEATURES)
    X[['Time','Amount']] = X[['Time','Amount']].abs()
    y = pd.Series([0]*200+[1]*20)
    return X, y


@pytest.mark.parametrize('name,expected', [('undersampled',(20,20)),('hybrid',(80,40))])
def test_sampler(name, expected):
    X,y = sample()
    _, yr = build_sampler(name).fit_resample(X,y)
    assert tuple(yr.value_counts().sort_index()) == expected


@pytest.mark.parametrize('model', MODELS)
def test_model(model):
    X,y = sample()
    pipe = build_pipeline(model, 'unsampled').fit(X,y)
    scores, threshold = prediction_scores(pipe,X.iloc[:5])
    assert scores.shape == (5,) and np.isfinite(scores).all()
    assert threshold == (0.0 if model == 'svm' else 0.5)


def test_fold_evaluation():
    X,y=sample()
    rows=run_configuration(X,y,'logistic','hybrid',StratifiedKFold(2,shuffle=True,random_state=42))
    assert len(rows)==2
    assert all(r['validation_rows']==110 and r['validation_fraud']==10 for r in rows)
    assert all(r['tn']+r['fp']+r['fn']+r['tp']==110 for r in rows)
