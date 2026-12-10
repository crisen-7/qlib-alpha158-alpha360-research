"""Verify data hashes, causal split boundaries and independently recomputed labels."""
import json,sys
import numpy as np
import pandas as pd
from scipy.special import ndtri
from common import ROOT,DATA,CFG,sha,write,folds,split_masks

def main():
    assert 'backtesting' in sys.executable.lower()
    manifest=json.loads((DATA/'manifest.json').read_text(encoding='utf8'))
    assert manifest['config_sha256']==sha(ROOT/'config.json')
    assert 'Unified Tushare' in manifest['price']
    for name,meta in manifest['files'].items():assert sha(DATA/name)==meta['sha256'],name
    raw=np.load(DATA/'raw.npy',mmap_mode='r');label=np.load(DATA/'raw_label.npy',mmap_mode='r')
    dates=np.load(DATA/'dates.npy');codes=np.load(DATA/'codes.npy');C,T,_=raw.shape
    assert len(np.unique(codes))==C and (np.diff(dates)>np.timedelta64(0,'D')).all()
    a=np.load(DATA/'pool_all_a.npy');s=np.load(DATA/'pool_small_tenth.npy')
    assert (~s|a).all();assert (s.sum(0)==np.ceil(a.sum(0)/10)).all()
    rng=np.random.default_rng(81);ci=rng.integers(C,size=10000);ti=rng.integers(T-10,size=10000)
    values=raw[ci[:,None],ti[:,None]+np.arange(1,11),0].astype(np.float64)
    calculated=(values[:,1:]/values[:,:-1]-1).mean(1);reference=label[ci,ti]
    np.testing.assert_array_equal(np.isfinite(calculated),np.isfinite(reference))
    np.testing.assert_allclose(calculated,reference,atol=2e-7,rtol=2e-5,equal_nan=True)
    for pool in CFG['pools']:
        mask=np.load(DATA/f'pool_{pool}.npy');y=np.load(DATA/f'y_{pool}.npy')
        for t in np.linspace(0,T-11,30,dtype=int):
            ix=np.flatnonzero(mask[:,t]&np.isfinite(label[:,t]))
            if len(ix)<2:continue
            target=ndtri((pd.Series(label[ix,t]).rank(method='average').to_numpy()-.5)/len(ix))
            np.testing.assert_allclose(y[ix,t],target,atol=2e-7)
    boundaries=[]
    for fold in folds(dates):
        tr,va,pr=split_masks(dates,fold);it=np.flatnonzero(tr);iv=np.flatnonzero(va)
        assert (dates[it+10]<np.datetime64(fold['valid_start'])).all()
        assert (dates[iv+10]<np.datetime64(fold['pred_start'])).all()
        assert not (tr&va|va&pr|tr&pr).any()
        boundaries.append(dict(**fold,last_train_signal=str(dates[it[-1]])[:10],last_train_label=str(dates[it[-1]+10])[:10],last_validation_signal=str(dates[iv[-1]])[:10],last_validation_label=str(dates[iv[-1]+10])[:10]))
    pd.DataFrame(boundaries).to_csv(ROOT/'purged_boundaries.csv',index=False)
    report=dict(status='passed',files=len(manifest['files']),shape=list(raw.shape),first=str(dates[0])[:10],last=str(dates[-1])[:10],
                label_recomputations=10000,max_finite_label_error=float(np.nanmax(abs(calculated-reference))),pool_counts_verified=True,
                rank_gaussian_verified=True,label_purges_verified=True,folds=len(boundaries),
                formal_models=len(boundaries)*len(CFG['feature_sets'])*len(CFG['pools'])*len(CFG['models'])*len(CFG['seeds']))
    write(ROOT/'preflight.json',report);print(json.dumps(report),flush=True)

if __name__=='__main__':main()
