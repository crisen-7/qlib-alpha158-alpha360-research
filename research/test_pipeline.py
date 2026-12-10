"""Isolated synthetic integration tests; never counted as research results."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.special import ndtri
import common,build_features,train
from prepare_data import gaussian_by_day
from models import CausalBlock

def main():
    test=common.ROOT/'tests';data=test/'data';cache=test/'cache';data.mkdir(parents=True,exist_ok=True);cache.mkdir(exist_ok=True)
    dates=pd.bdate_range('2014-06-02','2021-12-31');C,T=12,len(dates);rng=np.random.default_rng(17)
    close=10*np.exp(np.cumsum(rng.normal(0,.01,(C,T)),axis=1))
    raw=np.stack([close,close*.999,close*1.02,close*.98,close*1.001,rng.uniform(1e5,1e6,(C,T))],axis=-1).astype(np.float32)
    raw[0,150:155]=np.nan
    r=np.full((C,T),np.nan);r[:,1:]=close[:,1:]/close[:,:-1]-1
    label=np.full((C,T),np.nan)
    for t in range(T-10):label[:,t]=r[:,t+2:t+11].mean(axis=1)
    member=np.ones((C,T),bool);small=member.copy();small[2:]=False
    for n,a in [('raw',raw),('dates',dates.values),('codes',np.arange(1,C+1)),('raw_label',label),('valid_price',np.isfinite(raw).all(2)),
                ('pool_all_a',member),('pool_small_tenth',small),('y_all_a',gaussian_by_day(label,member)),('y_small_tenth',gaussian_by_day(label,small))]:np.save(data/(n+'.npy'),a)
    common.write(data/'manifest.json',dict(config_sha256=common.sha(common.ROOT/'config.json'),fields=['close','open','high','low','vwap','volume'],synthetic=True))
    for module in [common,build_features,train]:module.DATA=data;module.CACHE=cache
    build_features.main()
    f=train.Features('alpha360');ids=np.array([80,T+100]);manual=f.values(ids).transpose(0,2,1).reshape(2,360)
    from qlib.data import D
    from qlib.contrib.data.loader import Alpha360DL
    expr,names=Alpha360DL.get_feature_config()
    for j,ix in enumerate(ids):
        c,t=divmod(ix,T);actual=D.features([f'SZ{c+1:06d}'],expr,start_time=dates[t],end_time=dates[t]).to_numpy()[0]
        np.testing.assert_allclose(actual,manual[j],rtol=2e-6,atol=2e-6,equal_nan=True)
    # Explicit checks against independent small examples, label horizon and strict cutoffs.
    ties=gaussian_by_day(np.array([[1.],[1.],[3.]]),np.ones((3,1),bool)).ravel()
    np.testing.assert_allclose(ties,ndtri((np.array([1.5,1.5,3])-.5)/3),atol=1e-7)
    fold=common.folds(dates)[0];tr,va,pr=common.split_masks(dates,fold)
    assert fold['train_start']=='2015-01-01' and fold['valid_start']=='2020-01-01' and fold['pred_start']=='2021-01-01'
    assert (dates[np.flatnonzero(tr)+10]<'2020-01-01').all()
    assert (dates[np.flatnonzero(va)+10]<'2021-01-01').all()
    assert pr[-1] and not np.isfinite(label[:,-1]).any()
    block=CausalBlock(4,2,0).eval();a=torch.randn(2,4,30);b=a.clone();b[:,:,20:]+=10
    with torch.no_grad():torch.testing.assert_close(block(a)[:,:,:20],block(b)[:,:,:20])
    # Run every model against both data representations, save/load and predict, two tiny epochs.
    completed=[]
    for feature in common.CFG['feature_sets']:
        for model in common.CFG['models']:
            sys.argv=['train.py','--features',feature,'--pool','all_a','--year','2021','--model',model,'--seed',str(common.CFG['seeds'][0]),'--smoke']
            train.main();completed.append([feature,model]);print('SMOKE PASSED',feature,model,flush=True)
    common.write(test/'validation.json',dict(status='passed',synthetic=True,not_formal_training=True,models=completed,
          official_alpha360_agreement=True,gaussian_ties=True,label_purge=True,causal_tcn=True,prediction_independent_of_future_label=True))

if __name__=='__main__':main()
