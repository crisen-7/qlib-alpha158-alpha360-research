"""Bounded GPU/CPU queue, verified resume, OOM backoff and complete-seed ensembles."""
import os
os.environ.setdefault('QLIB_ROLLING_CACHE','/root/qlib_rolling_cache')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import itertools,json,subprocess,sys,time,argparse
from pathlib import Path
from filelock import FileLock
from common import ROOT,DATA,CFG,folds,write,sha
import numpy as np
from run_server import ensemble
from train import signature

def record(job):
    feature,pool,year,model,seed=job
    return dict(feature=feature,pool=pool,year=year,model=model,seed=seed)

def folder(job):
    return ROOT/'models'/job[0]/job[1]/str(job[2])/job[3]/str(job[4])

def gpu_job(job):return job[3] not in ('lightgbm','xgboost')

def gpu_free():
    try:return int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
    except Exception:return 0

class AdoptedProcess:
    """Observe an existing worker without interrupting its epoch or optimizer."""
    def __init__(self,pid,job):self.pid=pid;self.job=job
    def poll(self):
        proc=Path('/proc')/str(self.pid)
        try:
            cmd=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode()
            alive='parallel_worker.py' in cmd and f'--seed {self.job[4]}' in cmd
            if alive:return None
        except FileNotFoundError:pass
        return 0 if (folder(self.job)/'complete.json').exists() else 1

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--gpu-workers',type=int,default=8);ap.add_argument('--cpu-workers',type=int,default=1);ap.add_argument('--adopt');args=ap.parse_args()
    assert args.gpu_workers>0 and args.cpu_workers>=0
    with FileLock(str(ROOT/'server.lock'),timeout=0):
        jobs=list(itertools.product(CFG['feature_sets'],CFG['pools'],[f['year'] for f in folds(np.load(DATA/'dates.npy'))],CFG['models'],CFG['seeds']))
        sig=signature();done=set();active={};ensembled=set();retries={};errors=[];gpu_limit=args.gpu_workers
        for j in jobs:
            p=folder(j)/'complete.json'
            if p.exists():
                a=json.loads(p.read_text());assert a['signature']==sig and not a['smoke']
                assert a['prediction_sha256']==sha(folder(j)/'prediction.parquet')
                done.add(j)
        if args.adopt:
            for w in json.loads(Path(args.adopt).read_text())['workers']:
                j=tuple(w[k] for k in ['feature','pool','year','model','seed'])
                assert j in jobs
                if j not in done:active[j]=(AdoptedProcess(w['pid'],j),(ROOT/'logs'/('_'.join(map(str,j))+'.log')).open('a'))
        pending=[j for j in jobs if j not in done and j not in active]
        (ROOT/'logs').mkdir(exist_ok=True)
        write(ROOT/'parallel_execution.json',dict(gpu_workers=args.gpu_workers,cpu_workers=args.cpu_workers,neural_cpu_threads=2,tree_cpu_threads=CFG['cpu_threads'],batch_size=CFG['batch_size'],started_at=time.time(),initial_completed=len(done),implementation_sha256={n:sha(ROOT/n) for n in ['parallel_worker.py','run_parallel.py']},training_signature=sig))
        requested_limit=args.gpu_workers
        while pending or active:
            # Live limit changes never interrupt existing workers; OOM backoff
            # persists until the user explicitly changes the requested limit.
            control=ROOT/'parallel_control.json'
            if control.exists():
                requested=int(json.loads(control.read_text())['gpu_workers'])
                assert 1<=requested<=12
                if requested!=requested_limit:gpu_limit=requested;requested_limit=requested
            for j,(p,log) in list(active.items()):
                code=p.poll()
                if code is None:continue
                log.close();del active[j]
                if code==0:
                    a=json.loads((folder(j)/'complete.json').read_text());assert a['signature']==sig
                    assert sha(folder(j)/'prediction.parquet')==a['prediction_sha256'];done.add(j)
                else:
                    tail=(ROOT/'logs'/('_'.join(map(str,j))+'.log')).read_text(errors='replace')[-12000:]
                    if gpu_job(j) and ('out of memory' in tail.lower()) and retries.get(j,0)<3:
                        retries[j]=retries.get(j,0)+1;gpu_limit=max(1,gpu_limit-1);pending.append(j)
                    else:errors.append(dict(**record(j),exit_code=code,log_tail=tail[-2000:]))
            for group in dict.fromkeys(j[:4] for j in jobs):
                if group in ensembled or not all((*group,s) in done for s in CFG['seeds']):continue
                target=ROOT/'ensembles'/group[0]/group[1]/f'{group[2]}_{group[3]}.json'
                if target.exists():
                    a=json.loads(target.read_text());assert a['signature']==sig and a['sha256']==sha(target.with_suffix('.parquet'))
                else:ensemble(*group)
                ensembled.add(group)
            # Fail closed: let already-running jobs finish, then report errors.
            if not errors:
                for j in list(pending):
                    kind=gpu_job(j);used=sum(gpu_job(k)==kind for k in active)
                    limit=gpu_limit if kind else args.cpu_workers
                    if used>=limit:continue
                    memory=Path('/sys/fs/cgroup/memory.current')
                    if memory.exists() and int(memory.read_text())>100*1024**3:continue
                    # Leave a conservative 5 GiB headroom for new sequence jobs.
                    if kind and used and gpu_free()<5120:continue
                    log=(ROOT/'logs'/('_'.join(map(str,j))+'.log')).open('a')
                    command=[sys.executable,'-u',str(ROOT/'parallel_worker.py'),'--features',j[0],'--pool',j[1],'--year',str(j[2]),'--model',j[3],'--seed',str(j[4])]
                    env=os.environ.copy();env.update(OMP_NUM_THREADS='2' if kind else str(CFG['cpu_threads']),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2')
                    p=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env)
                    active[j]=(p,log);pending.remove(j)
            workers=[dict(**record(j),pid=p.pid,device='cuda' if gpu_job(j) else 'cpu') for j,(p,_) in active.items()]
            s=dict(stage='training' if not errors else 'draining_after_error',mode='parallel',completed=len(done),total=len(jobs),ensembles=len(ensembled),workers=workers,gpu_workers_limit=gpu_limit,cpu_workers_limit=args.cpu_workers,pending=len(pending),errors=errors,updated_at=time.time())
            if workers:s.update({k:v for k,v in workers[0].items() if k not in ('pid','device')})
            write(ROOT/'status.json',s)
            if errors and not active:raise RuntimeError(json.dumps(errors))
            time.sleep(3)
        write(ROOT/'status.json',dict(stage='training_and_ensembles_complete',mode='parallel',completed=len(done),total=len(jobs),ensembles=len(ensembled),workers=[]))

if __name__=='__main__':
    try:main()
    except BaseException as e:
        old=json.loads((ROOT/'status.json').read_text()) if (ROOT/'status.json').exists() else {}
        old.update(stage='failed',error=repr(e));write(ROOT/'status.json',old);raise
