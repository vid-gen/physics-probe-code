"""只应用原机位已锁定的头。不得在新机位fit、校准、重选层。"""
from camera_common import *
from scipy.special import expit

def predict(x,head):
    z=(x-head['pp_mean'])/head['pp_scale']
    if head['components'].size:z=z@head['components'].T
    out=M.regress_predict((head['mean'],head['intercept'],head['weight']),z)
    return expit(out).ravel() if str(head['head_kind'])=='logistic' else out

def number(y,p,t):
    if t=='future_contact':return float(R.roc_auc_score(y,p)) if len(np.unique(y))==2 else None
    if t=='direction':return float(M.angular_errors(y,p).mean())
    return float(M.r2(y,p))

def pair_ci(y,a,b,g,t,seed):
    units=[np.flatnonzero(g==u) for u in np.unique(g)];rng=np.random.default_rng(seed);values=[]
    for _ in range(1000):
        ix=np.concatenate([units[j] for j in rng.integers(len(units),size=len(units))])
        aa,bb=number(y[ix],a[ix],t),number(y[ix],b[ix],t)
        if aa is not None and bb is not None:values.append(bb-aa)
    return np.quantile(values,[.025,.975]).tolist()

def main():
    protocol=read(ROOT/'protocol.json');
    for m in ['B','L']:assert read(ROOT/'results'/f'feature_complete_{m}.json')['status']=='passed'
    allrows={r['episode_id']:r for r in records()};results=[];started=time.time();repro=0
    for task,targets in R.TARGETS.items():
        for model in ['B','L']:
            pp_sha=sha(ROOT/'results'/f'feature_protocol_{model}.json')
            rr=[r for r in records() if r['task']==task];index={r['episode_id']:i for i,r in enumerate(rr)}
            arrays={}
            for view in VIEWS:
                vv={k:[] for k in ['ordered_target','ordered_global','ordered_delta','terminal_target','terminal_delta']}
                for row in rr:
                    with np.load(feature_path(model,row,view)) as d:
                        meta=read(ep_path(row,view)/'complete.json')
                        assert str(d['protocol_sha'])==pp_sha and str(d['video_sha'])==meta['video_sha']
                        assert str(d['episode_id'])==row['episode_id'] and str(d['view'])==view
                        for k in vv:vv[k].append(d[k])
                arrays[view]={k:np.array(v,dtype='float64') for k,v in vv.items()}
            for seed in SEEDS:
                source_rows=C.task_rows(task,seed);_,_,test=R.split_masks(source_rows,seed)
                selected=[r for i,r in enumerate(source_rows) if test[i]]
                ix=[index[r['episode_id']] for r in selected]
                expected=next(s for s in protocol['test_splits'] if s['task']==task and s['seed']==seed)
                assert sorted(r['episode_id'] for r in selected)==expected['test_episode_ids']
                for mode in MODES:
                    key=R.feature_key(task,mode)
                    old_features=C.array(selected,model,key)
                    for target in targets:
                        directory=C.result_dir(model,task,seed,mode)/target;s=read(directory/'summary.json')
                        with np.load(directory/'locked_head.npz') as d:head={k:d[k] for k in d.files}
                        with np.load(directory/'predictions.npz') as d:old={k:d[k] for k in d.files}
                        assert np.array_equal(old['split']=='test',test)
                        assert np.array_equal(old['episode_id'][test],[r['episode_id'] for r in selected])
                        y=old['truth'][test];a=old['prediction'][test];groups=old['group'][test]
                        assert np.array_equal(R.y_for(selected,target),y)
                        layer=s['setting']['layer']-1
                        reproduction=predict(old_features[:,layer],head)
                        assert np.allclose(reproduction,a,atol=1e-10,rtol=1e-10),(task,target,model,mode)
                        repro+=1
                        for view in VIEWS:
                            pred=predict(arrays[view][key][ix,layer],head);assert pred.shape==y.shape and np.isfinite(pred).all()
                            met=R.metric(y,pred,target,groups);orig=R.metric(y,a,target,groups)
                            k='auroc' if target=='future_contact' else 'angle_mae_deg' if target=='direction' else 'r2'
                            outdir=ROOT/'results/predictions'/model/f'{task}_{seed}_{mode}_{view}'/target;outdir.mkdir(parents=True,exist_ok=True)
                            np.savez_compressed(outdir/'predictions.npz',truth=y,original=a,prediction=pred,constant=old['constant'][test],
                                group=groups,episode_id=old['episode_id'][test])
                            result=dict(task=task,target=target,model=model,seed=seed,mode=mode,view=view,metric=k,
                                original=orig,new=met,difference=met[k]-orig[k],paired_ci95=pair_ci(y,a,pred,groups,target,seed),
                                constant=s['constant'],layer=layer+1,alpha=s['setting']['alpha'],head_sha=s['head_sha'],
                                test_groups=len(np.unique(groups)),test_samples=len(y))
                            dump(outdir/'summary.json',result);results.append(result)
            state('evaluation',task=task,model=model,results=len(results),seconds=time.time()-started)
            print(json.dumps(read(ROOT/'job_state.json')),flush=True)
    assert len(results)==1512 and repro==756
    dump(ROOT/'results/comparison.json',results)
    dump(ROOT/'results/evaluation_complete.json',dict(status='passed',comparisons=len(results),original_prediction_reproductions=repro,seconds=time.time()-started))

if __name__=='__main__':main()
