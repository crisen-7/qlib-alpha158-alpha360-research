"""One purged fold/model/seed worker; reproducible validation-only model selection."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, json, random, time, platform, importlib.metadata
import numpy as np
import pandas as pd
import torch
from common import ROOT, DATA, CACHE, CFG, write, sha, folds, split_masks
from models import Network

def signature():
    return {p.name:sha(p) for p in [ROOT/'config.json',ROOT/'train.py',ROOT/'models.py',ROOT/'common.py',DATA/'manifest.json',CACHE/'feature_definition.json']}

class Features:
    def __init__(self,kind):
        self.kind=kind;self.raw=np.load(DATA/'raw.npy',mmap_mode='r');self.C,self.T,_=self.raw.shape
        self.x=np.load(CACHE/'alpha158.npy',mmap_mode='r') if kind=='alpha158' else None
        self.channels=158 if kind=='alpha158' else 6
    def values(self,ids,sequence=False):
        ids=np.asarray(ids,dtype=np.int64);c,t=np.divmod(ids,self.T)
        if self.kind=='alpha158':
            if sequence:
                ix=ids[:,None]+np.arange(-CFG['alpha158_sequence_length']+1,1)
                assert (t>=CFG['alpha158_sequence_length']-1).all()
                return np.asarray(self.x[ix])
            return np.asarray(self.x[ids])[:,None,:]
        assert (t>=59).all()
        z=np.array(self.raw[c[:,None],t[:,None]+np.arange(-59,1)],copy=True)
        denom=np.asarray(self.raw[c,t]);z[:,:,:5]/=denom[:,None,:1]
        z[:,:,5]/=denom[:,None,5]+1e-12
        return z
    def normalized(self,ids,stats,sequence=False,missing_mask=True):
        x=self.values(ids,sequence);missing=~np.isfinite(x)
        z=np.clip((x-stats['mean'])/stats['std'],-5,5).astype(np.float32)
        z[missing]=0 if missing_mask else np.nan
        return np.concatenate([z,missing.astype(np.float32)],axis=-1) if missing_mask else z

def indices(features,pool,fold):
    T=features.T
    member=np.load(DATA/f'pool_{pool}.npy',mmap_mode='r').reshape(-1)
    valid=np.load(DATA/'valid_price.npy',mmap_mode='r').reshape(-1)
    y=np.load(DATA/f'y_{pool}.npy',mmap_mode='r').reshape(-1)
    cached=CACHE/f'eligible_{features.kind}_{pool}.npy'
    stamp=CACHE/f'eligible_{features.kind}_{pool}.json'
    wanted=dict(data=sha(DATA/'manifest.json'),feature=sha(CACHE/'feature_definition.json'),config=sha(ROOT/'config.json'))
    if cached.exists() and stamp.exists() and json.loads(stamp.read_text())==wanted:
        ids=np.load(cached)
    else:
        ids=np.flatnonzero(member & valid);ids=ids[(ids%T>=59)]
        good=[]
        for start in range(0,len(ids),16384):
            part=ids[start:start+16384];x=features.values(part)
            good.append(part[np.isfinite(x).mean(axis=(1,2))>=CFG['feature_min_finite_fraction']])
        ids=np.concatenate(good);np.save(cached,ids);write(stamp,wanted)
    dates=np.load(DATA/'dates.npy');tr,va,pr=split_masks(dates,fold)
    result=[ids[mask[ids%T] & np.isfinite(y[ids])] for mask in [tr,va]]
    result.append(ids[pr[ids%T]]) # future label is NOT a requirement for prediction
    assert all(len(x)>0 for x in result)
    return (*result,y)

def fit_stats(features,ids):
    n=np.zeros(features.channels);s=n.copy();ss=n.copy()
    for begin in range(0,len(ids),8192):
        x=features.values(ids[begin:begin+8192]).reshape(-1,features.channels).astype(np.float64)
        ok=np.isfinite(x);x[~ok]=0;n+=ok.sum(0);s+=x.sum(0);ss+=(x*x).sum(0)
    mean=s/np.maximum(n,1);std=np.sqrt(np.maximum(ss/np.maximum(n,1)-mean*mean,0))
    std[(std<1e-8)|~np.isfinite(std)]=1
    return dict(mean=mean.astype(np.float32),std=std.astype(np.float32),observations=n)

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(CFG['cpu_threads']);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)

def predict_neural(model,features,ids,stats,sequence,device):
    model.eval();out=[]
    with torch.no_grad():
        for start in range(0,len(ids),CFG['batch_size']):
            x=torch.from_numpy(features.normalized(ids[start:start+CFG['batch_size']],stats,sequence)).to(device)
            out.append(model(x).cpu().numpy())
    return np.concatenate(out)

def neural(args,features,fit,valid,pred,y,stats,folder,sig):
    device='cuda' if torch.cuda.is_available() else 'cpu'
    sequence=args.model in ['gru','lstm','tcn','transformer']
    length=60 if args.features=='alpha360' else (CFG['alpha158_sequence_length'] if sequence else 1)
    net=Network(args.model,features.channels*2,length,CFG['hidden_size'],CFG['dropout']).to(device)
    optimizer=torch.optim.AdamW(net.parameters(),lr=CFG['learning_rate'],weight_decay=CFG['weight_decay'])
    rng=np.random.default_rng(args.seed);history=[];best=float('inf');bad=0;first=1;best_epoch=0
    last=folder/'last.pt'
    if last.exists():
        ck=torch.load(last,map_location=device,weights_only=False);assert ck['signature']==sig
        net.load_state_dict(ck['model']);optimizer.load_state_dict(ck['optimizer']);rng.bit_generator.state=ck['numpy_rng']
        torch.set_rng_state(ck['torch_rng'].cpu())
        if device=='cuda':torch.cuda.set_rng_state_all([x.cpu() for x in ck['cuda_rng']])
        history=ck['history'];best=ck['best'];bad=ck['bad'];best_epoch=ck['best_epoch'];first=ck['epoch']+1
    for epoch in range(first,CFG['max_epochs']+1):
        if bad>=CFG['patience']:break
        started=time.monotonic();net.train();order=rng.permutation(fit);total=0.
        for start in range(0,len(order),CFG['batch_size']):
            ix=order[start:start+CFG['batch_size']]
            x=torch.from_numpy(features.normalized(ix,stats,sequence)).to(device)
            target=torch.from_numpy(np.array(y[ix],dtype=np.float32)).to(device)
            optimizer.zero_grad(set_to_none=True);p=net(x);loss=((p-target)**2).mean()
            assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);optimizer.step()
            total+=float(loss.detach())*len(ix)
            if start%(CFG['batch_size']*20)==0:
                write(folder/'status.json',dict(state='training',model=args.model,seed=args.seed,epoch=epoch,max_epochs=CFG['max_epochs'],
                      batch=start//CFG['batch_size']+1,batches=int(np.ceil(len(order)/CFG['batch_size'])),updated_at=time.time()))
        vp=predict_neural(net,features,valid,stats,sequence,device);mse=float(np.mean((vp-y[valid])**2))
        row=dict(epoch=epoch,train_mse=total/len(fit),valid_mse=mse,seconds=time.monotonic()-started)
        history.append(row);print(json.dumps(row),flush=True);pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
        if mse<best-1e-6:
            best=mse;best_epoch=epoch;bad=0
            torch.save(dict(model=net.state_dict(),signature=sig,model_kind=args.model,channels=features.channels*2,length=length),folder/'best.pt')
        else:bad+=1
        ck=dict(model=net.state_dict(),optimizer=optimizer.state_dict(),numpy_rng=rng.bit_generator.state,
                torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device=='cuda' else [],
                history=history,best=best,bad=bad,best_epoch=best_epoch,epoch=epoch,signature=sig)
        torch.save(ck,folder/'last.tmp');(folder/'last.tmp').replace(last)
        write(folder/'status.json',dict(state='training',model=args.model,seed=args.seed,**row))
    ck=torch.load(folder/'best.pt',map_location=device,weights_only=False);net.load_state_dict(ck['model'])
    scores=predict_neural(net,features,pred,stats,sequence,device)
    reloaded=Network(args.model,features.channels*2,length,CFG['hidden_size'],CFG['dropout']).to(device);reloaded.load_state_dict(ck['model'])
    checkids=pred[:CFG['batch_size']]
    check=predict_neural(reloaded,features,checkids,stats,sequence,device)
    error=float(np.max(np.abs(scores[:len(check)]-check)));assert np.allclose(scores[:len(check)],check,atol=1e-6,rtol=1e-6)
    return scores,dict(best_epoch=best_epoch,validation_mse=best,reload_max_error=error,device=device,parameters=sum(p.numel() for p in net.parameters()))

def matrix(features,ids,stats):
    width=158 if features.kind=='alpha158' else 360
    x=np.empty((len(ids),width),np.float32)
    for start in range(0,len(ids),8192):
        z=features.normalized(ids[start:start+8192],stats,missing_mask=False)
        # Alpha360 flatten in Qlib's channel-major (CLOSE59..0, OPEN59..0, ...) order.
        x[start:start+len(z)]=z.transpose(0,2,1).reshape(len(z),-1)
    return x

def trees(args,features,fit,valid,pred,y,stats,folder,sig):
    x=matrix(features,fit,stats);v=matrix(features,valid,stats)
    started=time.monotonic();progress=[]
    def report(iteration,mse):
        if iteration%10==0 or iteration==1:
            row=dict(epoch=iteration,train_mse=None,valid_mse=float(mse),seconds=time.monotonic()-started)
            progress.append(row);pd.DataFrame(progress).to_csv(folder/'history.csv',index=False)
            write(folder/'status.json',dict(state='boosting',model=args.model,seed=args.seed,max_epochs=CFG['tree_rounds'],**row))
    if args.model=='lightgbm':
        import lightgbm as lgb
        model=lgb.LGBMRegressor(n_estimators=CFG['tree_rounds'],learning_rate=.03,num_leaves=31,max_depth=-1,
             min_child_samples=100,colsample_bytree=.8,subsample=.8,subsample_freq=1,reg_lambda=1.,
             random_state=args.seed,n_jobs=CFG['cpu_threads'],deterministic=True,force_col_wise=True,verbosity=-1)
        def on_iteration(env):report(env.iteration+1,env.evaluation_result_list[0][2])
        history={};model.fit(x,y[fit],eval_set=[(v,y[valid])],eval_metric='l2',callbacks=[lgb.early_stopping(CFG['tree_patience'],verbose=False),lgb.record_evaluation(history),on_iteration])
        vp=model.predict(v);model.booster_.save_model(str(folder/'best.txt'))
        reloaded=lgb.Booster(model_file=str(folder/'best.txt'));iteration=model.best_iteration_
    else:
        import xgboost as xgb
        class Progress(xgb.callback.TrainingCallback):
            def after_iteration(self,model,epoch,evals_log):
                report(epoch+1,evals_log['validation_0']['rmse'][-1]**2)
                return False
        model=xgb.XGBRegressor(n_estimators=CFG['tree_rounds'],learning_rate=.03,max_depth=6,min_child_weight=100,
              subsample=.8,colsample_bytree=.8,reg_lambda=1.,tree_method='hist',device='cpu',
              random_state=args.seed,n_jobs=CFG['cpu_threads'],early_stopping_rounds=CFG['tree_patience'],eval_metric='rmse',callbacks=[Progress()])
        model.fit(x,y[fit],eval_set=[(v,y[valid])],verbose=False);history=model.evals_result()
        vp=model.predict(v);model.save_model(folder/'best.ubj');reloaded=xgb.XGBRegressor();reloaded.load_model(folder/'best.ubj');iteration=model.best_iteration+1
    mse=float(np.mean((vp-y[valid])**2));del x,v
    out=[]
    for start in range(0,len(pred),32768):out.append(model.predict(matrix(features,pred[start:start+32768],stats)))
    scores=np.concatenate(out).astype(np.float32)
    check=reloaded.predict(matrix(features,pred[:64],stats));error=float(np.max(np.abs(check-scores[:64])))
    assert np.allclose(check,scores[:64],atol=1e-5,rtol=1e-5)
    write(folder/'history.json',history)
    return scores,dict(best_iteration=int(iteration),validation_mse=mse,reload_max_error=error,device='cpu')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--features',choices=CFG['feature_sets'],required=True)
    parser.add_argument('--pool',choices=CFG['pools'],required=True);parser.add_argument('--model',choices=CFG['models'],required=True)
    parser.add_argument('--year',type=int,required=True);parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    assert args.seed in CFG['seeds'];assert (CACHE/'ready.json').exists()
    fold=next(f for f in folds(np.load(DATA/'dates.npy')) if f['year']==args.year)
    folder=ROOT/('smoke_models' if args.smoke else 'models')/args.features/args.pool/str(args.year)/args.model/str(args.seed)
    folder.mkdir(parents=True,exist_ok=True);sig=signature()
    if (folder/'complete.json').exists():
        done=json.loads((folder/'complete.json').read_text());assert done['signature']==sig
        assert sha(folder/'prediction.parquet')==done['prediction_sha256'];print('VERIFIED COMPLETE');return
    seed_all(args.seed);features=Features(args.features);fit,valid,pred,y=indices(features,args.pool,fold)
    if args.smoke:
        # Deterministic bounded actual-data smoke, never counted as formal fits.
        fit=fit[np.linspace(0,len(fit)-1,min(4096,len(fit)),dtype=int)]
        valid=valid[np.linspace(0,len(valid)-1,min(1024,len(valid)),dtype=int)]
        pred=pred[np.linspace(0,len(pred)-1,min(1024,len(pred)),dtype=int)]
        CFG.update(max_epochs=2,tree_rounds=12,tree_patience=4)
    statpath=CACHE/f'stats_{args.features}_{args.pool}_{args.year}.npz'
    stamp=statpath.with_suffix('.json')
    wanted=dict(signature=sig,train_rows=len(fit))
    if not args.smoke and statpath.exists() and stamp.exists() and json.loads(stamp.read_text())==wanted:
        with np.load(statpath) as z:stats=dict(z)
    else:
        stats=fit_stats(features,fit)
        if not args.smoke:np.savez(statpath,**stats);write(stamp,wanted)
    np.savez(folder/'normalization.npz',**stats)
    pd.DataFrame([dict(**fold,train_rows=len(fit),validation_rows=len(valid),prediction_rows=len(pred),smoke=args.smoke)]).to_csv(folder/'split.csv',index=False)
    started=time.monotonic()
    run=trees if args.model in ['lightgbm','xgboost'] else neural
    scores,metrics=run(args,features,fit,valid,pred,y,stats,folder,sig)
    assert len(scores)==len(pred) and np.isfinite(scores).all()
    pd.DataFrame(dict(row_id=pred,score=scores)).to_parquet(folder/'prediction.parquet',index=False)
    packages={p:importlib.metadata.version(p) for p in ['numpy','pandas','torch','lightgbm','pyqlib']}
    import xgboost
    packages['xgboost']=xgboost.__version__
    write(folder/'complete.json',dict(signature=sig,fold=fold,model=args.model,seed=args.seed,features=args.features,pool=args.pool,smoke=args.smoke,
          train_rows=len(fit),validation_rows=len(valid),prediction_rows=len(pred),seconds=time.monotonic()-started,
          validation_zero_mse=float(np.mean(y[valid]**2)),prediction_sha256=sha(folder/'prediction.parquet'),environment=packages,**metrics))
    write(folder/'status.json',dict(state='complete',**metrics))

if __name__=='__main__': main()
