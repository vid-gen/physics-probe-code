"""On the same cleaned data and fixed future heads, compare concept deletion, donor exchange and random controls of the two models."""
from experiment_common import *
import numpy as np
E=load_module('bl22_edits',ROOT.parent/'physics_extra_interventions_20260918/edit_math.py')
SPECS=[('mass','mass_log10','future_displacement','terminal_speed'),
       ('force','force','future_displacement','terminal_speed'),
       ('friction','friction','future_displacement','terminal_speed'),
       ('gravity','gravity','future_drop','terminal_speed'),
       ('rotation','damping','future_angle','omega_terminal')]

def swap_metrics(y,base,p,donor):
    desired=y[donor]-y;change=p-base;valid=np.abs(desired)>1e-9
    return dict(donor_mae=float(np.mean(abs(p-y[donor]))),
        original_donor_mae=float(np.mean(abs(base-y[donor]))),
        direction_accuracy=float(np.mean(change[valid]*desired[valid]>0)) if valid.any() else None,
        change_mae=float(np.mean(abs(change-desired))))

def run_one(model,task,concept,future,aux,seed):
    out=ROOT/'results/interventions'/model/f'{task}_{seed}';out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():return read(out/'summary.json')
    rows=task_rows(task,seed);tr,va,te=R.split_masks(rows,seed);dev=tr|va
    source=result_dir(model,task,seed)/future;info=read(source/'summary.json')
    lock=sha(source/'locked_head.npz');layer=info['setting']['layer']-1
    features=array(rows,model,'ordered_target')[:,layer]
    with np.load(source/'locked_head.npz') as d:p={k:d[k] for k in d.files}
    z=(features-p['pp_mean'])/p['pp_scale'];z=z@p['components'].T
    head=(p['mean'],p['intercept'],p['weight']);predict=lambda x:M.regress_predict(head,x)
    y=R.y_for(rows,future);yc=R.y_for(rows,concept);ay=R.y_for(rows,aux)
    with np.load(source/'predictions.npz') as saved:
        assert np.array_equal(saved['episode_id'],np.array([r['episode_id'] for r in rows]))
        assert np.allclose(predict(z),saved['prediction'],rtol=1e-10,atol=1e-10)
    basis=E.LeaceBasis(z[dev]);eraser=basis.fit(yc[dev]);assert eraser.rank==1
    edev=eraser.erase(z[dev]);center=yc[dev]-yc[dev].mean()
    cov=lambda a:(a-a.mean(0)).T@center
    ratio=float(np.linalg.norm(cov(edev))/np.linalg.norm(cov(z[dev])))
    assert ratio<1e-7 and np.allclose(eraser.erase(edev),edev,atol=1e-8)
    auxiliary=E.LinearHead().fit(z[dev],ay[dev],1.)
    concept_head=E.LinearHead().fit(z[dev],yc[dev],1.)
    recover=E.LinearHead().fit(edev,yc[dev],1.)
    assert abs(M.r2(yc[dev],recover.predict(edev)))<1e-7
    x=z[te];yt=y[te];groups=np.array([r['group'] for r in rows])[te]
    concepts=yc[te];donor=np.zeros(len(x),dtype=int)
    for group in np.unique(groups):
        ix=np.flatnonzero(groups==group);assert len(ix)==4
        order=ix[np.argsort(concepts[ix])];assert len(np.unique(concepts[ix]))==4
        donor[order]=order[::-1]
    assert np.array_equal(donor[donor],np.arange(len(x)))
    base=predict(x);erased=eraser.erase(x);swapped=eraser.swap(x,x[donor]);pe=predict(erased);ps=predict(swapped)
    assert np.allclose(ps-base,(swapped-x)@p['weight'])
    assert np.allclose((swapped-x)[donor],-(swapped-x))
    assert np.allclose(eraser.swap(x,x),x)
    rng=np.random.default_rng(seed);controls=[];devgroups=np.array([r['group'] for r in rows])[dev]
    for iteration in range(100):
        for kind,span in [('random_full',None),('random_dev_support',basis.v)]:
            dx=-E.random_delta(x-eraser.mean,erased-x,rng,basis=span)
            ds=E.random_delta(x,swapped-x,rng,basis=span,donor=donor)
            controls.append(dict(kind=kind,iteration=iteration,erased_r2=M.r2(yt,predict(x+dx)),
                                 **swap_metrics(yt,base,predict(x+ds),donor)))
        shuffled=yc[dev].copy()
        for group in np.unique(devgroups):
            ix=np.flatnonzero(devgroups==group);shuffled[ix]=rng.permutation(shuffled[ix])
        null=basis.fit(shuffled)
        controls.append(dict(kind='within_group_label_shuffle',iteration=iteration,
            erased_r2=M.r2(yt,predict(null.erase(x))),**swap_metrics(yt,base,predict(null.swap(x,x[donor])),donor)))
    rng=np.random.default_rng(seed+22);units=[np.flatnonzero(groups==g) for g in np.unique(groups)]
    drops=[];improvements=[]
    for _ in range(1000):
        ix=np.concatenate([units[j] for j in rng.integers(len(units),size=len(units))])
        a,b=M.r2(yt[ix],base[ix]),M.r2(yt[ix],pe[ix])
        if a is not None and b is not None:drops.append(a-b)
        improvements.append(float(np.mean(abs(base[ix]-yt[donor[ix]]))-np.mean(abs(ps[ix]-yt[donor[ix]]))))
    actual_swap=swap_metrics(yt,base,ps,donor);actual_r2=M.r2(yt,pe)
    control_summary={}
    for kind in ['random_full','random_dev_support','within_group_label_shuffle']:
        cc=[r for r in controls if r['kind']==kind]
        control_summary[kind]=dict(erased_r2_median=float(np.median([r['erased_r2'] for r in cc])),
            erasure_more_damaging_fraction=(1+sum(r['erased_r2']<=actual_r2 for r in cc))/101,
            swap_donor_mae_median=float(np.median([r['donor_mae'] for r in cc])),
            swap_at_least_as_good_fraction=(1+sum(r['donor_mae']<=actual_swap['donor_mae'] for r in cc))/101)
    valvar=float(np.var(y[va]));val_r2=1-info['setting']['val_loss']/valvar
    result=dict(model=model,task=task,concept=concept,future=future,seed=seed,
        setting=info['setting'],test_groups=len(units),test_videos=len(yt),eraser_rank=eraser.rank,
        baseline=R.metric(yt,base,future,groups),erased=R.metric(yt,pe,future,groups),swap=actual_swap,
        aux=dict(target=aux,baseline_r2=M.r2(ay[te],auxiliary.predict(x)),erased_r2=M.r2(ay[te],auxiliary.predict(erased))),
        concept_readout=dict(baseline_r2=M.r2(yc[te],concept_head.predict(x)),erased_fixed_head_r2=M.r2(yc[te],concept_head.predict(erased)),
                     erased_refit_dev_r2=M.r2(yc[dev],recover.predict(edev)),erased_refit_test_r2=M.r2(yc[te],recover.predict(erased))),
        covariance_ratio=ratio,head_sha=lock,future_head_unchanged=True,validation_future_r2=val_r2,
        future_head_qualified=bool(val_r2>.2),control_summary=control_summary,controls=controls,
        intervals=dict(drop_r2_95=np.quantile(drops,[.025,.975]).tolist(),
                       donor_mae_improvement95=np.quantile(improvements,[.025,.975]).tolist(),unit='base_group',repetitions=1000),
        doses=[dict(dose=d,erased_r2=M.r2(yt,predict(eraser.erase(x,d))),
                    **swap_metrics(yt,base,predict(eraser.swap(x,x[donor],d)),donor)) for d in [0.,.5,1.]],
        limit='Concept and terminal state covary; feature editing is not an isolated physical intervention. Random-control tail fractions are exploratory, not multiplicity-corrected causal p-values.')
    np.savez_compressed(out/'predictions.npz',truth=yt,baseline=base,erased=pe,swapped=ps,donor=donor,group=groups,
         aux_truth=ay[te],aux_baseline=auxiliary.predict(x),aux_erased=auxiliary.predict(erased),
         episode_id=np.array([r['episode_id'] for r in rows])[te])
    np.savez_compressed(out/'eraser.npz',mean=eraser.mean,a=eraser.a,b=eraser.b)
    dump(out/'summary.json',result);return result

def main():
    assert read(ROOT/'results/readouts_ready.json')['status']=='passed'
    results=[]
    for model in ['B','L']:
        for spec in SPECS:
            for seed in SEEDS:
                r=run_one(model,*spec,seed);results.append(r)
                state('interventions',model=model,task=spec[0],seed=seed,completed=len(results),total=30)
                print(json.dumps(read(ROOT/'job_state.json')),flush=True)
    dump(ROOT/'results/all_interventions.json',results)
if __name__=='__main__':main()
