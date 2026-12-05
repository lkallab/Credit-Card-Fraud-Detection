import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from importlib.metadata import version
import pandas as pd
from src.config import ROOT, SEED, SHA256, CV_FOLDS, TEST_SIZE
from src.data import load_data, split_data
from src.models import MODELS
from src.sampling import SAMPLERS
from src.experiments import run_configuration

METRICS = ['average_precision', 'roc_auc', 'precision', 'recall', 'f1', 'mcc', 'balanced_accuracy', 'accuracy', 'specificity', 'fit_seconds', 'predict_seconds']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=['baseline', 'sampling'], required=True)
    p.add_argument('--models', nargs='+', choices=MODELS)
    args = p.parse_args()
    models = args.models or (list(MODELS) if args.stage == 'baseline' else list(MODELS[1:]))
    if args.stage == 'sampling' and 'majority' in models:
        p.error('Majority baseline is not part of sampling comparisons.')
    out = ROOT / 'results' / 'independent' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '_' + args.stage)
    out.mkdir(parents=True, exist_ok=False)
    metadata = dict(stage=args.stage, models=models, seed=SEED, folds=CV_FOLDS, test_size=TEST_SIZE,
                    dataset_sha256=SHA256, python=platform.python_version(), packages={k:version(k) for k in ['numpy','pandas','scikit-learn','imbalanced-learn','xgboost']}, status='running', test_evaluated=False)
    def save_metadata():
        (out/'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    save_metadata()
    rows = []
    try:
        X, _, y, _ = split_data(load_data())
        print(f'Development rows: {len(X)}; fraud: {int(y.sum())}. Test set reserved.', flush=True)
        for model in models:
            for sampling in (['unsampled'] if args.stage == 'baseline' else SAMPLERS):
                rows.extend(run_configuration(X, y, model, sampling))
                frame = pd.DataFrame(rows)
                frame.to_csv(out/'fold_metrics.csv', index=False)
                summary = frame.groupby(['model','sampling'])[METRICS].agg(['mean','std'])
                summary.columns = ['_'.join(c) for c in summary.columns]
                summary = summary.sort_values('average_precision_mean', ascending=False)
                summary.to_csv(out/'summary.csv')
        metadata['status'] = 'completed'
        print(summary[['average_precision_mean','average_precision_std','f1_mean','recall_mean','precision_mean']].to_string())
    except BaseException as exc:
        metadata['status'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
        metadata['error'] = repr(exc)
        raise
    finally:
        save_metadata()
        print(f'Results directory: {out}', flush=True)

if __name__ == '__main__':
    main()
