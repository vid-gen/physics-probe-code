"""Impossible-positive metrics and GPU group bootstrap; no fitting on test labels."""
from __future__ import annotations
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from mass_probe.evaluation.bootstrap import group_bootstrap_ci, paired_group_bootstrap_diff

METRICS = ('auroc', 'balanced_accuracy', 'pair_accuracy', 'lr_accuracy', 'strict_voe')

def youden_threshold(y, scores):
    y, scores = np.asarray(y), np.asarray(scores, dtype=float)
    if len(np.unique(y)) != 2: raise ValueError('Youden needs two training classes')
    fpr, tpr, thresholds = roc_curve(y, scores, drop_intermediate=False)
    finite = np.isfinite(thresholds)
    return float(thresholds[finite][np.argmax((tpr-fpr)[finite])])

def _prepare(frame):
    f = pd.DataFrame(frame).reset_index(drop=True)
    required = {'label','logit','quad_id','group_key'}
    if not required <= set(f): raise ValueError(f'Missing {required-set(f)}')
    if 'threshold' not in f: f['threshold'] = 0.0
    if not np.isfinite(f[['logit','threshold']].to_numpy(float)).all(): raise ValueError('nonfinite predictions')
    if not f.label.isin([0,1]).all(): raise ValueError('labels must be 0=possible,1=impossible')
    if 'clip_id' in f and f.clip_id.duplicated().any(): raise ValueError('evaluate each seed separately; duplicate clips')
    groups, gi = np.unique(f.group_key.astype(str), return_inverse=True)
    qv, qg = [], []
    for _, q in f.groupby('quad_id', sort=False):
        if len(q) != 4 or (q.label == 1).sum() != 2 or q.group_key.nunique() != 1:
            raise ValueError('Every evaluated quad must contain 2+2 clips in one group')
        neg = q.loc[q.label == 0,'logit'].to_numpy(float)
        pos = q.loc[q.label == 1,'logit'].to_numpy(float)
        dif = pos[:,None]-neg[None,:]
        summed = pos.sum()-neg.sum()
        qv.append([np.mean((dif>0)+0.5*(dif==0)), float(summed>0)+0.5*float(summed==0), float(pos.min()>neg.max())])
        qg.append(gi[q.index[0]])
    return f, groups, gi, np.asarray(qv).reshape(-1,3), np.asarray(qg,dtype=int)

def _draw_counts(n_groups,n_boot,seed):
    rng=np.random.default_rng(seed)
    out=np.zeros((n_boot+1,n_groups),dtype=np.float64)
    out[0]=1
    for b in range(n_boot): out[b+1]=np.bincount(rng.integers(n_groups,size=n_groups),minlength=n_groups)
    return out

def _samples(frame, counts, device='cuda'):
    f, groups, gi, qv, qg = _prepare(frame)
    if counts.shape[1] != len(groups): raise ValueError('group draw mismatch')
    dev=torch.device(device)
    y=torch.as_tensor(f.label.to_numpy(float),device=dev,dtype=torch.float64)
    pred=torch.as_tensor((f.logit.to_numpy()>=f.threshold.to_numpy()).astype(float),device=dev,dtype=torch.float64)
    scores=f.logit.to_numpy(float)
    _, score_bin=np.unique(scores,return_inverse=True)
    bins=torch.as_tensor(score_bin,device=dev,dtype=torch.long)
    group_ix=torch.as_tensor(gi,device=dev)
    quad_ix=torch.as_tensor(qg,device=dev)
    quad_values=torch.as_tensor(qv,device=dev,dtype=torch.float64)
    results=[]
    for start in range(0,len(counts),128):
        gc=torch.as_tensor(counts[start:start+128],device=dev,dtype=torch.float64)
        weights=gc[:,group_ix]
        wp,wn=weights*y,weights*(1-y)
        ps,ns=wp.sum(1),wn.sum(1)
        pb=torch.zeros((len(gc),int(score_bin.max())+1),device=dev,dtype=torch.float64)
        nb=torch.zeros_like(pb)
        pb.scatter_add_(1,bins.expand(len(gc),-1),wp)
        nb.scatter_add_(1,bins.expand(len(gc),-1),wn)
        auc=(pb*(nb.cumsum(1)-0.5*nb)).sum(1)/(ps*ns)
        bacc=0.5*((wp*pred).sum(1)/ps+(wn*(1-pred)).sum(1)/ns)
        qw=gc[:,quad_ix]
        qm=(qw@quad_values)/qw.sum(1,keepdim=True)
        results.append(torch.cat([auc[:,None],bacc[:,None],qm],1).cpu().numpy())
    return np.concatenate(results)

def evaluate_predictions(frame,n_boot=2000,seed=0,device='cuda'):
    f,groups,_,qv,_=_prepare(frame)
    if not len(groups): raise ValueError('empty predictions')
    vals=_samples(f,_draw_counts(len(groups),n_boot,seed),device)
    result={k:float(vals[0,i]) for i,k in enumerate(METRICS)}
    result.update(n_clips=len(f),n_quads=len(qv),n_groups=len(groups),n_boot=n_boot,score_direction='positive=impossible; plausibility=-logit')
    result['ci']={k:{'lo':float(np.nanquantile(vals[1:,i],.025)), 'hi':float(np.nanquantile(vals[1:,i],.975)), 'n_valid':int(np.isfinite(vals[1:,i]).sum())} for i,k in enumerate(METRICS)} if n_boot else {}
    return result

metric_summary=evaluate_predictions

def paired_bootstrap(frame_a,frame_b,metric='auroc',n_boot=2000,seed=0,device='cuda'):
    a,b=pd.DataFrame(frame_a).copy(),pd.DataFrame(frame_b).copy()
    if 'clip_id' in a and 'clip_id' in b:
        if set(a.clip_id)!=set(b.clip_id): raise ValueError('paired bootstrap requires identical clip sets')
        a=a.sort_values('clip_id').reset_index(drop=True); b=b.set_index('clip_id').loc[a.clip_id].reset_index()
    for col in ['label','quad_id','group_key']:
        if not np.array_equal(a[col].to_numpy(),b[col].to_numpy()): raise ValueError(f'paired {col} mismatch')
    _,groups,_,_,_=_prepare(a)
    counts=_draw_counts(len(groups),n_boot,seed)
    diff=(_samples(a,counts,device)-_samples(b,counts,device))[:,METRICS.index(metric)]
    valid=diff[1:][np.isfinite(diff[1:])]
    p=min(1.,float((1+np.sum(np.abs(valid-diff[0])>=abs(diff[0])))/(len(valid)+1)))
    return {'delta':float(diff[0]),'lo':float(np.quantile(valid,.025)),'hi':float(np.quantile(valid,.975)), 'lo90':float(np.quantile(valid,.05)), 'hi90':float(np.quantile(valid,.95)), 'p_value':p, 'n_boot':n_boot, 'n_valid':len(valid), 'metric':metric}

def paired_metric_difference(frame,metric_a='pair_accuracy',metric_b='balanced_accuracy',n_boot=2000,seed=0,device='cuda'):
    _,groups,_,_,_=_prepare(frame)
    v=_samples(frame,_draw_counts(len(groups),n_boot,seed),device)
    d=v[:,METRICS.index(metric_a)]-v[:,METRICS.index(metric_b)]
    return {'delta':float(d[0]),'lo':float(np.nanquantile(d[1:],.025)),'hi':float(np.nanquantile(d[1:],.975))}

def holm(p_values):
    p=np.asarray(p_values,dtype=float)
    if not len(p): return []
    order=np.argsort(p); out=np.empty_like(p)
    out[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    return out.tolist()

def evaluate_repeated(frame,n_boot=2000,seed=0,device='cuda'):
    """Mean metric across seeds, with identical group draws in each repeat."""
    f=pd.DataFrame(frame)
    if 'seed' not in f: return evaluate_predictions(f,n_boot,seed,device)
    frames=[z for _,z in f.groupby('seed',sort=True)]
    prepared=[_prepare(z) for z in frames]
    groups=prepared[0][1]
    if any(not np.array_equal(groups,z[1]) for z in prepared): raise ValueError('seeds cover different groups')
    counts=_draw_counts(len(groups),n_boot,seed)
    values=np.mean([_samples(z,counts,device) for z in frames],axis=0)
    out={k:float(values[0,i]) for i,k in enumerate(METRICS)}
    out.update(n_clips=len(frames[0]),n_quads=len(prepared[0][3]),n_groups=len(groups),n_seeds=len(frames),n_boot=n_boot)
    out['ci']={k:{'lo':float(np.nanquantile(values[1:,i],.025)),'hi':float(np.nanquantile(values[1:,i],.975))} for i,k in enumerate(METRICS)} if n_boot else {}
    return out

def paired_repeated(frame_a,frame_b,metric='auroc',n_boot=2000,seed=0,device='cuda'):
    a,b=pd.DataFrame(frame_a),pd.DataFrame(frame_b)
    seed_values=sorted(set(a.seed)&set(b.seed))
    if set(a.seed)!=set(b.seed): raise ValueError('models must have identical seeds')
    diffs=[]
    for s in seed_values:
        aa=a[a.seed==s].sort_values('clip_id').reset_index(drop=True)
        bb=b[b.seed==s].sort_values('clip_id').reset_index(drop=True)
        for c in ['clip_id','label','group_key','quad_id']:
            if not np.array_equal(aa[c].to_numpy(),bb[c].to_numpy()): raise ValueError('paired repeat mismatch '+c)
        groups=_prepare(aa)[1]
        counts=_draw_counts(len(groups),n_boot,seed)
        diffs.append((_samples(aa,counts,device)-_samples(bb,counts,device))[:,METRICS.index(metric)])
    d=np.mean(diffs,axis=0); valid=d[1:][np.isfinite(d[1:])]
    return dict(delta=float(d[0]),lo=float(np.quantile(valid,.025)),hi=float(np.quantile(valid,.975)),lo90=float(np.quantile(valid,.05)),hi90=float(np.quantile(valid,.95)),p_value=float((1+(np.abs(valid-d[0])>=abs(d[0])).sum())/(len(valid)+1)))

def metric_difference_repeated(frame,metric_a='pair_accuracy',metric_b='balanced_accuracy',n_boot=2000,seed=0,device='cuda'):
    f=pd.DataFrame(frame);frames=[z for _,z in f.groupby('seed')]
    groups=_prepare(frames[0])[1];counts=_draw_counts(len(groups),n_boot,seed)
    if any(not np.array_equal(groups,_prepare(z)[1]) for z in frames):raise ValueError('repeat group mismatch')
    v=np.mean([_samples(z,counts,device) for z in frames],axis=0)
    diff=v[:,METRICS.index(metric_a)]-v[:,METRICS.index(metric_b)]
    return dict(delta=float(diff[0]),lo=float(np.nanquantile(diff[1:],.025)),hi=float(np.nanquantile(diff[1:],.975)))

def stratified_paired_samples(frame_a,frame_b,stratum='law',metric='auroc',n_boot=2000,seed=0,device='cuda'):
    """Mean per-stratum AUC difference, jointly resampling groups across strata/seeds."""
    a,b=pd.DataFrame(frame_a),pd.DataFrame(frame_b)
    groups=np.unique(a.group_key.astype(str));counts=_draw_counts(len(groups),n_boot,seed)
    means=[]
    if set(a.seed)!=set(b.seed):raise ValueError('seed sets differ')
    for s in sorted(a.seed.unique()):
        parts=[]
        for law,aa in a[a.seed==s].groupby(stratum):
            aa=aa.sort_values('clip_id').reset_index(drop=True)
            bb=b[(b.seed==s)&(b[stratum]==law)].sort_values('clip_id').reset_index(drop=True)
            for col in ['clip_id','label','group_key','quad_id']:
                if not np.array_equal(aa[col].to_numpy(),bb[col].to_numpy()):raise ValueError('paired stratum mismatch '+col)
            subset_groups=_prepare(aa)[1];indices=np.searchsorted(groups,subset_groups)
            draw=counts[:,indices]
            parts.append((_samples(aa,draw,device)-_samples(bb,draw,device))[:,METRICS.index(metric)])
        means.append(np.mean(parts,axis=0))
    return np.mean(means,axis=0)
