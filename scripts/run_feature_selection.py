"""E3/E4: development-only feature comparisons and stability analysis."""
import argparse
import json
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import version
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from src.config import ROOT, SEED, SHA256, CV_FOLDS, TEST_SIZE, FEATURES
from src.data import load_data, split_data
from src.models import build_model
from src.experiments import prediction_scores
from src.evaluation import evaluate
from src.feature_selection import (CONFIGS, BUDGETS, INNER_FOLDS, MI_THRESHOLD, prepare,
                                   select_subsets, stability_rows)
from scripts.run_experiments import METRICS


def run_fold(X, y, tr, va, fold, cv_seed, configs, models):
    start = time.perf_counter()
    a, b = prepare(X.iloc[tr], X.iloc[va])
    preprocessing_seconds = time.perf_counter() - start
    yt, yv = y.iloc[tr], y.iloc[va]
    start = time.perf_counter()
    subsets, budgets, inner = select_subsets(X.iloc[tr], yt, a, configs)
    selection_seconds = time.perf_counter() - start
    selection = [dict(cv_seed=cv_seed, fold=fold, configuration=k, n_features=len(subsets[k]),
                      features=','.join(subsets[k]), budget=str(budgets.get(k,'')),
                      shared_preprocessing_seconds=preprocessing_seconds,
                      shared_selection_seconds=selection_seconds) for k in configs]
    rows = []
    for k in configs:
        features = subsets[k]
        for name in models:
            model = build_model(name)
            start = time.perf_counter()
            model.fit(a[features].to_numpy(), yt)
            fit = time.perf_counter() - start
            start = time.perf_counter()
            scores, threshold = prediction_scores(model, b[features].to_numpy())
            predict = time.perf_counter() - start
            metrics = evaluate(yv, scores, threshold)
            rows.append(dict(cv_seed=cv_seed, fold=fold, configuration=k, model=name,
                             sampling='unsampled', n_features=len(features),
                             fit_seconds=fit, predict_seconds=predict,
                             validation_rows=len(va), validation_fraud=int(yv.sum()), **metrics))
            print(f'seed={cv_seed} fold={fold} {k} {name:8} features={len(features):2} AP={metrics["average_precision"]:.6f} F1={metrics["f1"]:.6f} fit={fit:.2f}s predict={predict:.2f}s', flush=True)
    return rows, selection, [dict(cv_seed=cv_seed, outer_fold=fold, **r) for r in inner]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', nargs='+', choices=['xgboost','knn'], default=['xgboost','knn'])
    p.add_argument('--configs', nargs='+', choices=CONFIGS, default=list(CONFIGS))
    p.add_argument('--cv-seeds', nargs='+', type=int, default=[SEED])
    p.add_argument('--selection-only', action='store_true', help='E4: skip downstream model evaluation')
    args = p.parse_args()
    args.configs = list(dict.fromkeys(args.configs))
    args.cv_seeds = list(dict.fromkeys(args.cv_seeds))
    args.models = [] if args.selection_only else list(dict.fromkeys(args.models))
    out = ROOT/'results'/'independent'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'_feature_selection')
    out.mkdir(parents=True)
    metadata = dict(stage='feature_stability' if args.selection_only else 'feature_selection',
                    models=args.models, configurations=args.configs, cv_seeds=args.cv_seeds,
                    model_seed=SEED, split_seed=SEED, inner_seed=SEED, folds=CV_FOLDS,
                    inner_folds=INNER_FOLDS, budgets=BUDGETS, mi_threshold=MI_THRESHOLD,
                    test_size=TEST_SIZE, dataset_sha256=SHA256, test_evaluated=False,
                    python=platform.python_version(), packages={k:version(k) for k in ['numpy','pandas','scikit-learn','imbalanced-learn','xgboost']}, status='running')
    def save():
        (out/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    save()
    rows, selections, inner = [], [], []
    try:
        X, _, y, _ = split_data(load_data())
        print(f'Development rows: {len(X)}; fraud: {int(y.sum())}. Test set reserved.',flush=True)
        for seed in args.cv_seeds:
            cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
            for fold,(tr,va) in enumerate(cv.split(X,y),1):
                print(f'Starting seed={seed}, fold={fold}',flush=True)
                r,s,i = run_fold(X,y,tr,va,fold,seed,args.configs,args.models)
                rows.extend(r); selections.extend(s); inner.extend(i)
                sf = pd.DataFrame(selections)
                sf.to_csv(out/'selected_features.csv',index=False)
                pairs, freq = stability_rows(sf, FEATURES)
                pd.DataFrame(pairs,columns=['configuration','seed_a','fold_a','seed_b','fold_b','jaccard']).to_csv(out/'jaccard.csv',index=False)
                pd.DataFrame(freq).to_csv(out/'feature_frequency.csv',index=False)
                if inner:
                    pd.DataFrame(inner).to_csv(out/'inner_scores.csv',index=False)
                if rows:
                    frame = pd.DataFrame(rows)
                    frame.to_csv(out/'fold_metrics.csv',index=False)
                    summary = frame.groupby(['model','configuration'])[METRICS+['n_features']].agg(['mean','std'])
                    summary.columns = ['_'.join(c) for c in summary.columns]
                    summary.to_csv(out/'summary.csv')
        if rows:
            print(summary[['average_precision_mean','f1_mean','n_features_mean']].to_string())
        metadata['status']='completed'
    except BaseException as exc:
        metadata['status']='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed'
        metadata['error']=repr(exc)
        raise
    finally:
        save()
        print(f'Results directory: {out}',flush=True)

if __name__ == '__main__':
    main()
