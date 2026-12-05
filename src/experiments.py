import time
import numpy as np
from imblearn.pipeline import Pipeline
from .preprocessing import build_preprocessor
from .sampling import build_sampler
from .models import build_model
from .data import development_cv
from .evaluation import evaluate


def build_pipeline(model, sampling):
    sampler = build_sampler(sampling)
    steps = sampler.steps if isinstance(sampler, Pipeline) else [('sampling', sampler)]
    return Pipeline([('preprocessing', build_preprocessor()), *steps,
                     ('classifier', build_model(model))])


def prediction_scores(pipeline, X):
    if hasattr(pipeline, 'predict_proba'):
        idx = list(pipeline.classes_).index(1)
        return pipeline.predict_proba(X)[:, idx], 0.5
    return pipeline.decision_function(X), 0.0


def run_configuration(X, y, model, sampling, cv=None):
    cv = development_cv() if cv is None else cv
    rows = []
    for fold, (train, val) in enumerate(cv.split(X, y), 1):
        pipeline = build_pipeline(model, sampling)
        start = time.perf_counter()
        pipeline.fit(X.iloc[train], y.iloc[train])
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        scores, threshold = prediction_scores(pipeline, X.iloc[val])
        predict_seconds = time.perf_counter() - start
        result = evaluate(y.iloc[val], scores, threshold)
        rows.append(dict(model=model, sampling=sampling, fold=fold,
                         training_rows=len(train), validation_rows=len(val),
                         validation_fraud=int(y.iloc[val].sum()),
                         fit_seconds=fit_seconds, predict_seconds=predict_seconds, **result))
        print(f'{model:9} {sampling:12} fold={fold} AP={result["average_precision"]:.6f} F1={result["f1"]:.6f} fit={fit_seconds:.2f}s predict={predict_seconds:.2f}s', flush=True)
    return rows
