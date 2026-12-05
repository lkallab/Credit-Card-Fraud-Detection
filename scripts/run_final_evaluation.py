"""Run once in two stages: prepare, then evaluate. Never delete the guard to tune."""
import argparse,json,hashlib,platform,time
from importlib.metadata import version
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import precision_recall_curve,roc_curve
from src.config import ROOT,SHA256,SEED,TEST_SIZE,FEATURES
from src.data import load_data,split_data
from src.final_evaluation import POLICIES,fit_artifact,predict,freeze_thresholds,bootstrap_intervals
from src.evaluation import evaluate
from src.thresholds import CONFIGS,COST_RATIOS

OUT=ROOT/'results'/'final_v5'
GUARD=OUT/'test_started.lock'
PACKAGES=['numpy','pandas','scikit-learn','imbalanced-learn','xgboost','joblib']

def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')

def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def source_hashes():
    return {str(p.relative_to(ROOT)).replace('\\','/'):digest(p) for p in sorted((ROOT/'src').glob('*.py'))}|{'scripts/run_final_evaluation.py':digest(Path(__file__))}

def environment(): return dict(python=platform.python_version(),packages={p:version(p) for p in PACKAGES})

def protocol():
    return dict(primary=['t1','default'],policies={k:list(v) for k,v in POLICIES.items()},configurations={k:list(CONFIGS[k]) for k in POLICIES},dataset_sha256=SHA256,seed=SEED,test_size=TEST_SIZE,threshold_cv_folds=5,bootstrap_repetitions=1000,bootstrap_seed=42,cost_ratios=list(COST_RATIOS),decision_rule='score >= threshold',environment=environment(),source_sha256=source_hashes())

def load_split():
    X,Xt,y,yt=split_data(load_data())
    if (len(X),int(y.sum()),len(Xt),int(yt.sum()))!=(226980,378,56746,95): raise ValueError('Unexpected split counts')
    return X,Xt,y,yt

def prepare():
    OUT.mkdir(parents=True,exist_ok=False)
    p=protocol(); write_json(OUT/'protocol.json',p)
    X,_,y,_=load_split(); records={}
    for config in POLICIES:
        print(f'{config}: development OOF threshold fitting',flush=True)
        start=time.perf_counter(); thresholds=freeze_thresholds(X,y,config); oof_seconds=time.perf_counter()-start
        start=time.perf_counter(); artifact=fit_artifact(X,y,config); fit_seconds=time.perf_counter()-start
        path=OUT/f'{config}.joblib'; joblib.dump(artifact,path,compress=3)
        records[config]=dict(thresholds=thresholds,features=artifact['features'],artifact_sha256=digest(path),oof_seconds=oof_seconds,fit_seconds=fit_seconds,model_parameters=artifact['model'].get_params())
        print(f'{config}: features={len(artifact["features"])} thresholds={thresholds}',flush=True)
    # Some estimator parameters can contain NaN; use JSON-safe representation.
    for r in records.values():
        r['model_parameters']={k:repr(v) for k,v in r['model_parameters'].items()}
    write_json(OUT/'frozen_models.json',records)
    write_json(OUT/'prepared.json',dict(protocol_sha256=digest(OUT/'protocol.json'),models_sha256=digest(OUT/'frozen_models.json'),test_evaluated=False))
    print('Prepared. No test predictions generated.',flush=True)

def run_test():
    if GUARD.exists(): raise RuntimeError('Test evaluation already started; refusing repeated evaluation')
    manifest=json.loads((OUT/'prepared.json').read_text()); p=json.loads((OUT/'protocol.json').read_text()); records=json.loads((OUT/'frozen_models.json').read_text())
    if p!=protocol() or digest(OUT/'protocol.json')!=manifest['protocol_sha256'] or digest(OUT/'frozen_models.json')!=manifest['models_sha256']: raise ValueError('Frozen protocol or environment changed')
    artifacts={}
    for config in POLICIES:
        path=OUT/f'{config}.joblib'
        if digest(path)!=records[config]['artifact_sha256']: raise ValueError('Artifact changed')
        artifacts[config]=joblib.load(path)
    _,X,_,y=load_split()
    # Atomic exclusive creation BEFORE any test prediction. Failure also consumes the run.
    with GUARD.open('x',encoding='utf-8') as f: f.write('Test evaluation started. Do not remove for model tuning.\n')
    rows=[]; intervals=[]; timings=[]
    for config,artifact in artifacts.items():
        start=time.perf_counter(); scores=predict(artifact,X); seconds=time.perf_counter()-start
        policies=records[config]['thresholds']; timings.append(dict(configuration=config,predict_seconds=seconds,n_features=len(artifact['features'])))
        precision,recall,threshold=precision_recall_curve(y,scores)
        pd.DataFrame(dict(precision=precision,recall=recall,threshold=[*threshold,float('nan')])).to_csv(OUT/f'{config}_pr.csv',index=False)
        fpr,tpr,threshold=roc_curve(y,scores,drop_intermediate=False)
        pd.DataFrame(dict(fpr=fpr,tpr=tpr,threshold=threshold)).to_csv(OUT/f'{config}_roc.csv',index=False)
        for policy,t in policies.items():
            row=dict(configuration=config,policy=policy,feasible=t is not None)
            if t is not None:
                row.update(evaluate(y,scores,t)); row.update({f'cost_{r}':r*row['fn']+row['fp'] for r in COST_RATIOS})
                row['constraint_met']=row['precision']>=.9 if policy=='precision_90' else None
            rows.append(row); print(row,flush=True)
        pd.DataFrame(rows).to_csv(OUT/'test_metrics.csv',index=False)
        print(f'{config}: bootstrap intervals',flush=True)
        intervals.extend(dict(configuration=config,**r) for r in bootstrap_intervals(y,scores,policies,n=p['bootstrap_repetitions'],seed=p['bootstrap_seed']))
        pd.DataFrame(intervals).to_csv(OUT/'bootstrap_intervals.csv',index=False)
        pd.DataFrame(timings).to_csv(OUT/'timings.csv',index=False)
    write_json(OUT/'completed.json',dict(test_evaluated=True,status='completed',test_rows=len(y),fraud=int(y.sum()),primary=p['primary']))
    print(f'Final results: {OUT}',flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('stage',choices=['prepare','evaluate']); parser.add_argument('--confirm-frozen',action='store_true'); args=parser.parse_args()
    if args.stage=='prepare': prepare()
    elif args.confirm_frozen: run_test()
    else: parser.error('Evaluation requires --confirm-frozen after reviewing the frozen protocol')

if __name__=='__main__': main()
