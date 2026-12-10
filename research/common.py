"""Shared configuration, audit hashes and purged annual folds."""
import hashlib, json, os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT/'config.json').read_text(encoding='utf8'))
DATA = Path(os.environ.get('QLIB_ROLLING_DATA', str(ROOT/'data')))
CACHE = Path(os.environ.get('QLIB_ROLLING_CACHE', str(ROOT/'cache')))

def write(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding='utf8')
    tmp.replace(path)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()

def folds(dates):
    dates = pd.DatetimeIndex(dates)
    start_year = pd.Timestamp(CFG['signal_start']).year
    result = []
    for year in range(start_year+6, dates[-1].year+1):
        result.append(dict(year=year, train_start=f'{year-6}-01-01',
                           valid_start=f'{year-1}-01-01', pred_start=f'{year}-01-01',
                           pred_end=min(pd.Timestamp(f'{year}-12-31'), dates[-1]).strftime('%Y-%m-%d')))
    return result

def split_masks(dates, fold):
    """Purge using LABEL END date, not an assumed number of calendar days."""
    dates = pd.DatetimeIndex(dates)
    horizon = max(CFG['label_offsets'])
    ends = np.full(len(dates), np.datetime64('NaT'), dtype='datetime64[ns]')
    ends[:-horizon] = dates.values[horizon:]
    tr = (dates >= fold['train_start']) & (dates < fold['valid_start']) & (ends < np.datetime64(fold['valid_start']))
    va = (dates >= fold['valid_start']) & (dates < fold['pred_start']) & (ends < np.datetime64(fold['pred_start']))
    pr = (dates >= fold['pred_start']) & (dates <= fold['pred_end'])
    return np.asarray(tr), np.asarray(va), np.asarray(pr)
