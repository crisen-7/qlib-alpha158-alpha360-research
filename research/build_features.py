"""Use Qlib's actual Alpha158 expressions; Alpha360 is constructed lazily from raw history."""
import inspect, json, os, multiprocessing
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
from common import ROOT, DATA, CACHE, CFG, sha, write

def initialize_worker(provider,path,dates,expressions):
    import qlib
    qlib.init(provider_uri=provider,region='cn',kernels=1,expression_cache=None,dataset_cache=None,logging_level=40)
    global WORK_X,WORK_DATES,WORK_EXPR
    WORK_X=np.load(path,mmap_mode='r+');WORK_DATES=pd.DatetimeIndex(dates);WORK_EXPR=expressions

def compute_stock(job):
    from qlib.data import D
    c,symbol=job;T=len(WORK_DATES)
    frame=D.features([symbol],WORK_EXPR,start_time=WORK_DATES[0],end_time=WORK_DATES[-1])
    frame=frame.droplevel('instrument').reindex(WORK_DATES)
    assert frame.shape==(T,158)
    WORK_X[c*T:(c+1)*T]=frame.to_numpy(np.float32);WORK_X.flush()
    return symbol

def main():
    import qlib
    from qlib.contrib.data.loader import Alpha158DL, Alpha360DL
    from qlib.data import D
    CACHE.mkdir(parents=True,exist_ok=True)
    meta=json.loads((DATA/'manifest.json').read_text(encoding='utf8'))
    assert meta['config_sha256']==sha(ROOT/'config.json')
    raw=np.load(DATA/'raw.npy',mmap_mode='r'); codes=np.load(DATA/'codes.npy'); dates=pd.DatetimeIndex(np.load(DATA/'dates.npy'))
    C,T,_=raw.shape; provider=CACHE/'provider'
    for d in ['calendars','instruments','features']: (provider/d).mkdir(parents=True,exist_ok=True)
    (provider/'calendars/day.txt').write_text('\n'.join(dates.strftime('%Y-%m-%d'))+'\n')
    instruments=[]
    for c,code in enumerate(codes):
        symbol=('SH' if str(code).zfill(6).startswith('6') else 'SZ')+str(code).zfill(6)
        instruments.append(f'{symbol}\t{dates[0]:%Y-%m-%d}\t{dates[-1]:%Y-%m-%d}')
        folder=provider/'features'/symbol.lower(); folder.mkdir(exist_ok=True)
        for j,name in enumerate(meta['fields']):
            np.concatenate([np.array([0],np.float32),raw[c,:,j]]).astype('<f4').tofile(folder/(name+'.day.bin'))
    (provider/'instruments/all.txt').write_text('\n'.join(instruments)+'\n')
    qlib.init(provider_uri=str(provider),region='cn',kernels=1,expression_cache=None,dataset_cache=None)
    expressions,names=Alpha158DL.get_feature_config(); assert len(names)==158
    expressions360,names360=Alpha360DL.get_feature_config(); assert len(names360)==360
    definition=dict(qlib_version=qlib.__version__,alpha158=dict(names=names,expressions=expressions),
                    alpha360=dict(names=names360,expressions=expressions360),
                    loader_sha256=sha(inspect.getfile(Alpha158DL)),builder_sha256=sha(ROOT/'build_features.py'),data_manifest_sha256=sha(DATA/'manifest.json'))
    if (CACHE/'feature_definition.json').exists():
        assert json.loads((CACHE/'feature_definition.json').read_text())==definition
    write(CACHE/'feature_definition.json',definition)
    path=CACHE/'alpha158.npy'
    x=np.lib.format.open_memmap(path,mode='r+' if path.exists() else 'w+',dtype='float32',shape=(C*T,158))
    done_path=CACHE/'completed_codes.json'
    done=set(json.loads(done_path.read_text()) if done_path.exists() else [])
    x.flush()
    jobs=[(c,line.split('\t')[0]) for c,line in enumerate(instruments) if line.split('\t')[0] not in done]
    with ProcessPoolExecutor(max_workers=min(8,os.cpu_count() or 1),mp_context=multiprocessing.get_context('spawn'),
                             initializer=initialize_worker,initargs=(str(provider),str(path),dates.values,expressions)) as executor:
        futures=[executor.submit(compute_stock,j) for j in jobs]
        for future in as_completed(futures):
            done.add(future.result());write(done_path,sorted(done))
            if len(done)%50==0 or len(done)==C:print('features',len(done),C,flush=True)
    write(CACHE/'ready.json',dict(status='complete',shape=list(x.shape),definition_sha256=sha(CACHE/'feature_definition.json'),
                                alpha158_sha256=sha(path),alpha360='lazy exact 6x60, raw volume normalization'))

if __name__=='__main__':main()
