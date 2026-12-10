"""CSMAR HFQ raw cube and historical pools. No feature or future-label pool selection."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtri
from common import ROOT, DATA, CFG, write, sha, folds

ALIASES = {22:1872,43:1914,300114:302132,601313:601360}
COLS = ['Stkcd','Trddt','Markettype','Trdsta','Filling','Opnprc','Hiprc','Loprc','Clsprc','Dnshrtrd','Dnvaltrd','Dsmvtll','Adjprcwd']

def name_intervals():
    files = sorted((ROOT/'input/names').glob('*.parquet'))
    if not files: raise RuntimeError('Historical names unavailable')
    names = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    names = names.dropna(subset=['ts_code','start_date','name'])
    names = names[names.ts_code.str.fullmatch(r'\d{6}\.(SH|SZ)',na=False)].copy()
    names['code'] = names.ts_code.str[:6].astype(int).replace(ALIASES)
    names['end_date'] = names.end_date.fillna('99999999').replace('', '99999999')
    names = names.groupby(['code','name','start_date'],as_index=False).end_date.min()
    starts = names[['code','start_date']].drop_duplicates().sort_values(['code','start_date'])
    starts['next_start'] = starts.groupby('code').start_date.shift(-1)
    names = names.merge(starts, on=['code','start_date'], validate='many_to_one')
    end = (pd.to_datetime(names.next_start, format='%Y%m%d')-pd.Timedelta(days=1)).dt.strftime('%Y%m%d').fillna('99999999')
    names['end_date'] = np.minimum(names.end_date, end)
    return names[names.name.str.contains(r'^\*?S?ST|^PT|退',case=False,na=False)]

def gaussian_by_day(raw, member):
    result = np.full(raw.shape, np.nan, np.float32)
    for t in range(raw.shape[1]):
        ix = np.flatnonzero(member[:,t] & np.isfinite(raw[:,t]))
        if len(ix) >= 2:
            rank = pd.Series(raw[ix,t]).rank(method='average').to_numpy()
            result[ix,t] = ndtri((rank-.5)/len(ix))
    return result

def main():
    DATA.mkdir(exist_ok=True)
    unified=ROOT/'input/unified_manifest.json'
    assert unified.exists(), 'Run unify_sources.py first; mixed vendor adjustment is forbidden'
    assert json.loads(unified.read_text(encoding='utf8'))['fresh_factors_receipt']==sha(ROOT/'input/fresh_factors_ready.json')
    source=ROOT/'unified_daily'
    if (DATA/'manifest.json').exists():
        raise RuntimeError('Prepared data exists; use a new directory for a different snapshot')
    files = [p for p in sorted(source.glob('*.csv')) if p.stem >= CFG['warmup_start']]
    # First pass retains only actual exchange sessions and discovers historical codes.
    days=[]; codes=set(); manifest=[]
    for p in files:
        f=pd.read_csv(p,usecols=['Stkcd','Markettype','Filling'])
        hs=f.Markettype.isin([1,4,16,32])
        if not (hs & f.Filling.eq(0)).any(): continue
        days.append(p.stem); codes.update(f.loc[hs,'Stkcd'].astype(int))
        manifest.append(dict(name=p.name,sha256=sha(p)))
    codes=np.array(sorted(codes)); dates=pd.DatetimeIndex(days)
    C,T=len(codes),len(dates); code_index=pd.Index(codes)
    np.save(DATA/'codes.npy',codes); np.save(DATA/'dates.npy',dates.values)
    raw=np.lib.format.open_memmap(DATA/'raw.npy',mode='w+',dtype='float32',shape=(C,T,6)); raw[:]=np.nan
    close=np.full((C,T),np.nan,np.float64)
    eligible=np.zeros((C,T),bool); small=eligible.copy(); valid_price=eligible.copy()
    master=pd.read_parquet(ROOT/'input/master.parquet').copy()
    master=master[master.ts_code.str.fullmatch(r'\d{6}\.(SH|SZ)',na=False)].copy()
    master['code']=master.ts_code.str[:6].astype(int)
    assert not master.code.duplicated().any(); master=master.set_index('code')
    canonical=pd.Series(codes).replace(ALIASES)
    listing=pd.to_datetime(canonical.map(master.list_date),format='%Y%m%d',errors='coerce')
    mature=(listing+pd.DateOffset(months=12)).to_numpy()
    delisting=pd.to_datetime(canonical.map(master.delist_date),format='%Y%m%d',errors='coerce').fillna(pd.Timestamp('2099-12-31')).to_numpy()
    assert listing.notna().all(), f'Missing listing metadata: {codes[listing.isna()]}'
    risk=np.zeros((C,T),bool); paused=risk.copy()
    daystr=dates.strftime('%Y%m%d').to_numpy()
    for event in name_intervals().itertuples():
        ci=np.flatnonzero(canonical.eq(event.code))
        if len(ci): risk[np.ix_(ci, (daystr>=event.start_date)&(daystr<=event.end_date))]=True
    for event in pd.read_csv(CFG['pauses'],dtype=str).itertuples():
        code=ALIASES.get(int(event.ts_code[:6]),int(event.ts_code[:6])); ci=np.flatnonzero(canonical.eq(code))
        if len(ci): paused[np.ix_(ci,(daystr>=event.start_date)&(daystr<=event.end_date))]=True
    counts=[]
    for t,day in enumerate(days):
        f=pd.read_csv(source/(day+'.csv'),usecols=COLS)
        f=f[f.Markettype.isin([1,4,16,32]) & f.Filling.isin([0,1])].copy()
        assert not f.Stkcd.duplicated().any(); assert f.Trddt.eq(day).all()
        ci=code_index.get_indexer(f.Stkcd); assert (ci>=0).all()
        ratio=f.Adjprcwd.to_numpy()/f.Clsprc.to_numpy()
        price=f[['Clsprc','Opnprc','Hiprc','Loprc']].to_numpy()*ratio[:,None]
        volume=f.Dnshrtrd.to_numpy(float)
        ok=np.isfinite(price).all(1)&(price>0).all(1)&np.isfinite(volume)&(volume>=0)&f.Filling.eq(0).to_numpy()
        vwap=np.divide(f.Dnvaltrd.to_numpy(float),volume,out=np.full(len(f),np.nan),where=volume>0)*ratio
        values=np.column_stack([price,vwap,volume])
        raw[ci[ok],t]=values[ok]; close[ci[ok],t]=f.Adjprcwd.to_numpy()[ok]
        valid_price[ci[ok],t]=True
        mv=f.Dsmvtll.to_numpy(float)
        e=f.Trdsta.eq(1).to_numpy() & (dates[t].to_datetime64()>=mature[ci]) & (dates[t].to_datetime64()<delisting[ci]) & ~risk[ci,t] & ~paused[ci,t] & np.isfinite(mv)&(mv>0)
        entities=canonical.iloc[ci[e]]; assert not entities.duplicated().any()
        eligible[ci[e],t]=True
        ix=np.flatnonzero(e); ix=ix[np.lexsort((f.Stkcd.to_numpy()[ix],mv[ix]))]
        small[ci[ix[:int(np.ceil(len(ix)/10))]],t]=True
        counts.append(dict(date=day,all_a=int(e.sum()),small_tenth=int(small[:,t].sum()),valid_price=int(ok.sum())))
        if t%250==0: print('prepare',t,T,flush=True)
    raw.flush()
    # Daily returns on the market calendar; never skip missing sessions or fill suspended days.
    ret=np.full_like(close,np.nan); ret[:,1:]=close[:,1:]/close[:,:-1]-1
    y=np.zeros_like(close); count=np.zeros(close.shape,np.uint8)
    for offset in CFG['label_offsets']:
        r=ret[:,offset:]; y[:,:-offset]+=np.nan_to_num(r,nan=0); count[:,:-offset]+=np.isfinite(r)
    y/=len(CFG['label_offsets']); y[count!=len(CFG['label_offsets'])]=np.nan
    for name,array in [('raw_label',y),('valid_price',valid_price),('pool_all_a',eligible),('pool_small_tenth',small),
                       ('y_all_a',gaussian_by_day(y,eligible)),('y_small_tenth',gaussian_by_day(y,small))]:
        np.save(DATA/(name+'.npy'),array)
    pd.DataFrame(counts).to_csv(DATA/'pool_counts.csv',index=False)
    assert (small.sum(0)==np.ceil(eligible.sum(0)/10)).all()
    write(ROOT/'folds.json',folds(dates))
    write(DATA/'source_manifest.json',manifest)
    write(DATA/'manifest.json',dict(status='prepared',shape=[C,T,6],first=str(dates[0].date()),last=str(dates[-1].date()),
          fields=['close','open','high','low','vwap','volume'],price='Unified Tushare adj_factor / historical first factor applied to all raw OHLC and amount/volume VWAP',
          volume='raw shares',missing='Filling!=0 price invalid; strict 9 daily returns required for label',
          source_files=len(manifest),source_manifest_sha256=sha(DATA/'source_manifest.json'),config_sha256=sha(ROOT/'config.json'),
          unified_manifest_sha256=sha(unified),
          historical_metadata={str(p):sha(p) for p in [ROOT/'input/master.parquet',Path(CFG['pauses'])]+sorted((ROOT/'input/names').glob('*.parquet'))},
          files={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in sorted(DATA.glob('*.npy'))}))
    print('PREPARED',C,T,flush=True)

if __name__=='__main__': main()
