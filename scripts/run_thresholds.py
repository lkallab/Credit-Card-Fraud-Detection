"""Run E5 on development data only. No held-out predictions."""
import argparse,json,platform,time
from datetime import datetime,timezone
from importlib.metadata import version
import pandas as pd
from src.config import ROOT,SEED,SHA256,TEST_SIZE,CV_FOLDS
from src.data import load_data,split_data,development_cv
from src.thresholds import CONFIGS,COST_RATIOS,evaluate_fold


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--configs',nargs='+',choices=CONFIGS,default=list(CONFIGS))
    args=p.parse_args()
    configs=list(dict.fromkeys(args.configs))
    out=ROOT/'results'/'independent'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'_thresholds')
    out.mkdir(parents=True)
    meta=dict(stage='thresholds',configurations={k:CONFIGS[k] for k in configs},seed=SEED,folds=CV_FOLDS,inner_folds=3,test_size=TEST_SIZE,dataset_sha256=SHA256,test_evaluated=False,cost_ratios=COST_RATIOS,python=platform.python_version(),packages={k:version(k) for k in ['numpy','pandas','scikit-learn','imbalanced-learn','xgboost']},status='running')
    rows=[]
    def save():
        (out/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
        if not rows:return
        df=pd.DataFrame(rows);df.to_csv(out/'fold_metrics.csv',index=False)
        keys=['configuration','objective']; summary=df.groupby(keys).agg(folds_attempted=('feasible','size'),folds_feasible=('feasible','sum'))
        valid=df[df.feasible]
        if not valid.empty:
            metrics=['threshold','average_precision','f1','mcc','precision','recall','roc_auc','balanced_accuracy','n_features']
            agg=valid.groupby(keys)[metrics].agg(['mean','std']);agg.columns=['_'.join(c) for c in agg.columns]
            counts=valid.groupby(keys)[['tp','fp','fn','tn',*[f'cost_{r}' for r in COST_RATIOS]]].sum().add_suffix('_sum')
            summary=summary.join(agg).join(counts)
        summary.to_csv(out/'summary.csv')
        return summary
    save()
    try:
        X,_,y,_=split_data(load_data()); print(f'Development rows: {len(X)}; fraud: {int(y.sum())}. Test set reserved.',flush=True)
        for config in configs:
            for fold,(tr,va) in enumerate(development_cv().split(X,y),1):
                print(f'Starting {config} fold={fold}',flush=True); start=time.perf_counter()
                result=evaluate_fold(X,y,tr,va,config,fold)
                for row in result:
                    row['shared_fold_seconds']=time.perf_counter()-start
                    if row['feasible']:
                        print(f'{config} fold={fold} {row["objective"]:12} t={row["threshold"]:.8g} F1={row["f1"]:.6f} recall={row["recall"]:.6f} FP={row["fp"]}',flush=True)
                    else: print(f'{config} fold={fold} {row["objective"]}: infeasible on inner scores',flush=True)
                rows.extend(result);save()
        meta['status']='completed'
    except BaseException as exc:
        meta['status']='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed';meta['error']=repr(exc);raise
    finally:
        save();print(f'Results directory: {out}',flush=True)

if __name__=='__main__':main()
