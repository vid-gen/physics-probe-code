"""Per-layer small MLP: layer chosen on validation only, fixed 400 epochs; separate weights per physical quantity."""
from b_common import *
import argparse
import mlp_math as N

def run(rows,x,model,task,seed):
    tr,va,te=R.split_masks(rows,seed);dev=tr|va;groups=np.array([str(r['group']) for r in rows]);preps=[]
    for layer in range(x.shape[1]):
        pp=M.Representation().fit(x[tr,layer],'pca16');rp=M.Representation().fit(x[dev,layer],'pca16')
        preps.append((pp,pp.transform(x[:,layer]),rp,rp.transform(x[:,layer])))
    summaries=[]
    for target in R.TARGETS[task]:
        folder=ROOT/'results/mlp'/model/f'{task}_{seed}'/target;folder.mkdir(parents=True,exist_ok=True)
        if (folder/'summary.json').exists(): summaries.append(read(folder/'summary.json'));continue
        y=R.y_for(rows,target);meta=dict(model=model,task=task,target=target,seed=seed,hidden=128,epochs=400,
            train_groups=len(np.unique(groups[tr])),val_groups=len(np.unique(groups[va])),test_groups=len(np.unique(groups[te])))
        if np.sum((y[tr]-y[tr].mean(0))**2)<1e-18:
            s=dict(**meta,status='not_testable',reason='training labels have no variance');dump(folder/'summary.json',s);summaries.append(s);continue
        curves=[];best=None
        for layer,(pp,z,rp,rz) in enumerate(preps):
            init_seed=seed+layer+1;classifier=target=='future_contact'
            h=N.fit_mlp(z[tr],y[tr],classification=classifier,seed=init_seed)
            pv=N.predict(h,z[va]);loss=float(R.log_loss(y[va],pv,labels=[0,1])) if classifier else float(np.mean((pv-y[va])**2))
            refit=N.fit_mlp(rz[dev],y[dev],classification=classifier,seed=init_seed)
            pred=N.predict(refit,rz);setting=dict(layer=layer+1,val_loss=loss,seed=init_seed)
            curves.append(dict(setting=setting,test=R.metric(y[te],pred[te],target,groups[te])))
            if best is None or (loss,layer)<best['key']:
                best=dict(key=(loss,layer),pp=rp,head=refit,prediction=pred,setting=setting)
        p=best['prediction'];pp=best['pp'];h=best['head'];const=R.constant_prediction(y[dev],len(rows),target)
        save_predictions(folder/'predictions.npz',rows,seed,y,p,const)
        np.savez_compressed(folder/'locked_head.npz',pp_mean=pp.mean,pp_scale=pp.scale,components=pp.components,
            label_mean=h['mean'],label_scale=h['scale'],classification=h['classification'],vector=h['vector'],**N.parameters(h))
        normal=G.result_dir(model,task,seed)/target
        with np.load(normal/'predictions.npz') as d:
            assert np.array_equal(d['episode_id'],[r['episode_id'] for r in rows]);baseline=d['prediction'].copy()
        s=dict(**meta,status='complete',setting=best['setting'],metrics=R.metric(y[te],p[te],target,groups[te]),
            constant=R.metric(y[te],const[te],target,groups[te]),all_layers=curves,
            bootstrap=R.bootstrap(y[te],p[te],groups[te],target,seed,1000),
            mlp_minus_ridge_ci=paired_ci(y[te],baseline[te],p[te],groups[te],target,seed),
            head_sha=sha(folder/'locked_head.npz'),selection='validation layer only; fixed 400 epochs; train+val refit')
        dump(folder/'summary.json',s);summaries.append(s)
        state('mlp',model=model,task=task,target=target,seed=seed);print(read(ROOT/'job_state.json'),flush=True)
    return summaries

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',choices=MODELS,required=True);args=ap.parse_args();check_protocol()
    assert read(G.ROOT/'results'/f'readouts_{args.model}.json')['status']=='passed'
    result=[]
    for task in R.TARGETS:
        rows=G.task_rows(task,SEEDS[0]);x=G.array(rows,args.model,R.feature_key(task,'ordered'))
        for seed in SEEDS:result.extend(run(rows,x,args.model,task,seed))
    assert len(result)==sum(map(len,R.TARGETS.values()))*len(SEEDS)
    dump(ROOT/'results'/f'mlp_{args.model}.json',dict(status='passed',results=result))

if __name__=='__main__':main()
