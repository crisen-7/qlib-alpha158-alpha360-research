"""Serial resumable queue, per-model three-seed ensemble; fail closed on any worker error."""
import itertools,json,os,subprocess,sys,time
if os.name=='posix':os.environ.setdefault('QLIB_ROLLING_CACHE','/root/qlib_rolling_cache')
import numpy as np
import pandas as pd
from filelock import FileLock
from common import ROOT,DATA,CACHE,CFG,folds,write,sha

def ensemble(feature,pool,year,model):
    base=ROOT/'models'/feature/pool/str(year)/model
    data=[];audits=[]
    for seed in CFG['seeds']:
        folder=base/str(seed);audit=json.loads((folder/'complete.json').read_text())
        assert not audit['smoke'];assert audit['seed']==seed
        assert sha(folder/'prediction.parquet')==audit['prediction_sha256']
        data.append(pd.read_parquet(folder/'prediction.parquet'));audits.append(audit)
    for f in data[1:]:np.testing.assert_array_equal(f.row_id,data[0].row_id)
    assert all(a['signature']==audits[0]['signature'] for a in audits)
    rows=data[0].row_id.to_numpy();dates=np.load(DATA/'dates.npy');codes=np.load(DATA/'codes.npy');T=len(dates)
    out=pd.DataFrame(dict(row_id=rows,date=dates[rows%T],code=codes[rows//T],score=np.mean(np.stack([f.score.to_numpy() for f in data]),axis=0),
             label=np.load(DATA/'raw_label.npy',mmap_mode='r').reshape(-1)[rows],
             gaussian_label=np.load(DATA/f'y_{pool}.npy',mmap_mode='r').reshape(-1)[rows]))
    for seed,f in zip(CFG['seeds'],data):out[f'seed_{seed}']=f.score.to_numpy()
    dest=ROOT/'ensembles'/feature/pool;dest.mkdir(parents=True,exist_ok=True)
    target=dest/f'{year}_{model}.parquet';out.to_parquet(target,index=False)
    daily=[]
    for date,g in out.groupby('date'):
        v=g.dropna(subset=['label','score'])
        if len(v)<20 or v.score.nunique()<2 or v.label.nunique()<2:ic=rankic=np.nan
        else:ic=v.score.corr(v.label);rankic=v.score.corr(v.label,method='spearman')
        daily.append(dict(date=date,n=len(v),ic=ic,rank_ic=rankic))
    pd.DataFrame(daily).to_csv(dest/f'{year}_{model}_ic.csv',index=False)
    write(target.with_suffix('.json'),dict(seeds=CFG['seeds'],averaging='arithmetic mean of all three raw prediction scores, no seed selection',
                 rows=len(out),sha256=sha(target),signature=audits[0]['signature']))

def main():
    os.environ.setdefault('QLIB_ROLLING_CACHE','/root/qlib_rolling_cache')
    with FileLock(str(ROOT/'server.lock'),timeout=0):
        if not (CACHE/'ready.json').exists():
            write(ROOT/'status.json',dict(stage='building_official_features'))
            subprocess.run([sys.executable,'-u',str(ROOT/'build_features.py')],check=True)
        jobs=list(itertools.product(CFG['feature_sets'],CFG['pools'],[f['year'] for f in folds(np.load(DATA/'dates.npy'))],CFG['models']))
        total=len(jobs)*len(CFG['seeds']);done=0
        for feature,pool,year,model in jobs:
            for seed in CFG['seeds']:
                write(ROOT/'status.json',dict(stage='training',completed=done,total=total,feature=feature,pool=pool,year=year,model=model,seed=seed))
                logdir=ROOT/'logs';logdir.mkdir(exist_ok=True)
                with (logdir/f'{feature}_{pool}_{year}_{model}_{seed}.log').open('a') as log:
                    subprocess.run([sys.executable,'-u',str(ROOT/'train.py'),'--features',feature,'--pool',pool,'--year',str(year),'--model',model,'--seed',str(seed)],stdout=log,stderr=subprocess.STDOUT,check=True)
                done+=1
            ensemble(feature,pool,year,model)
        write(ROOT/'status.json',dict(stage='training_and_ensembles_complete',completed=done,total=total))

if __name__=='__main__':
    try:main()
    except BaseException as e:
        previous=json.loads((ROOT/'status.json').read_text()) if (ROOT/'status.json').exists() else {}
        previous.update(stage='failed',error=repr(e));write(ROOT/'status.json',previous);raise
