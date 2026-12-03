"""Material classification stages. All selection uses validation; Fixed never refits."""
from __future__ import annotations
import argparse
import csv
import json
import os
import sys
import time
import traceback
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
import mfeat as MF
import m_cls as MC
T6 = HERE.parents[1]
DEFAULT_RES = T6 / 'results/genesis_material'
CONDS = ('normal', 'static', 'terminal', 'shuffle', 'reverse', 'yaw35', 'elev15', 'box', 'cylinder')
SEEDS = (91801, 91802, 91803)

def write_json(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')

def masks(rs, seed):
    a = np.array([r['splits'][str(seed)] for r in rs])
    return tuple(a == s for s in ('train', 'val', 'test'))

def metrics(y, pred, k):
    cm = np.zeros((k,k), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    assert (cm.sum(1) > 0).all(), 'all classes must occur in evaluation split'
    return float(np.mean(cm.diagonal()/cm.sum(1))), cm.tolist()

def load(model, cond):
    rs = MF.rows('material', MF.WINDOW[model], cond)
    x, axis = MF.load(model, MF.WINDOW[model], cond, rs)
    return rs, x, axis

def check(model, res, conditions=CONDS):
    records = []
    for cond in conditions:
        rs, x, axis = load(model, cond)
        assert x.shape[0] == len(rs) and len(axis) == x.shape[1]
        assert len(axis) == MF.NBLOCKS[model] + (model == 'vggt_1b'), (model, len(axis))
        records.append(dict(cond=cond, n=len(rs), shape=list(x.shape), axis=axis))
        del x
    write_json(T6 / 'features/genesis_mat' / f'EXTRACT_OK_{model}.json', dict(model=model, checks=records))
    return records

def feature_diff(model, res, conditions=CONDS):
    if model not in ('dinov3_vitl16', 'vggt_1b', 'qwen3vl_8b_vis'):
        return []
    rs, xo, axis = load(model, 'normal')
    records=[]
    compared={}
    for cond in ('shuffle','reverse'):
        if cond not in conditions: continue
        xc, ac = MF.load(model, MF.WINDOW[model], cond, rs)
        assert axis == ac
        compared[cond]=xc
        delta = xc - xo
        rel = np.linalg.norm(delta, axis=-1) / np.maximum(np.linalg.norm(xo,axis=-1),1e-12)
        records.append(dict(model=model, cond=cond, reference='normal', n=len(rs),
                            max_abs=float(np.abs(delta).max()), rel_norm_median=float(np.median(rel)),
                            rel_norm_max=float(rel.max()), exactly_equal=bool(np.array_equal(xc,xo))))
    if model == 'qwen3vl_8b_vis' and all(c in compared for c in ('shuffle','reverse')):
        delta=compared['reverse']-compared['shuffle']
        rel=np.linalg.norm(delta,axis=-1)/np.maximum(np.linalg.norm(compared['shuffle'],axis=-1),1e-12)
        records.append(dict(model=model,cond='reverse',reference='shuffle',n=len(rs),max_abs=float(np.abs(delta).max()),
            rel_norm_median=float(np.median(rel)),rel_norm_max=float(rel.max()),exactly_equal=bool(np.array_equal(compared['reverse'],compared['shuffle']))))
    if records:
        p=res/'per_model'/model/'feature_diff.csv'; p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    return records

def run(model, cond, res, device):
    od=res/'per_model'/model/cond; od.mkdir(parents=True,exist_ok=True)
    (od/'HEADS_VERIFIED').unlink(missing_ok=True)
    rs,x,axis=load(model,cond)
    result=MC.run(x,rs,axis,od,model,device=device)
    (od/'HEADS_VERIFIED').unlink(missing_ok=True)
    result.update(cond=cond,window=MF.WINDOW[model],frames=32 if MF.WINDOW[model]=='w32' else 33)
    write_json(od/f'layerwise_{model}.json',result)
    for rd,rj in result['readers'].items():
        for seed,sj in rj['splits'].items():
            for rec in sj['layers']:
                hp=Path(rec['head_path']); pp=Path(rec['prediction_path'])
                assert hp.is_file() and pp.is_file(), (hp,pp)
                replay=MC.predict(hp,x[:,rec['idx']],device=device)
                with np.load(pp) as d:
                    assert np.array_equal(replay,d['scores']), (model,cond,rd,seed,rec['idx'],'head replay')
    (od/'HEADS_VERIFIED').write_text(time.strftime('%F %T')+'\nall layers/splits scores replay bitwise\n')
    return result

def fixed(model, res, device, conditions=CONDS[1:]):
    base=res/'per_model'/model
    if res.resolve() == DEFAULT_RES.resolve():
        assert set(conditions) == set(CONDS[1:]), 'Production Fixed requires all eight transfer conditions'
    (base/'FIXED_DONE').unlink(missing_ok=True)
    nd=base/'normal'; assert (nd/'HEADS_VERIFIED').exists()
    j=json.loads((nd/f'layerwise_{model}.json').read_text())
    result=dict(model=model,window=MF.WINDOW[model],K=j['K'],classes=j['classes'],class_indices=j['class_indices'],seeds=j['seeds'],cells=[])
    for cond in conditions:
        rs,x,axis=load(model,cond)
        assert axis==j['axis']
        y, names, actual = MC.labels(rs)
        assert names == j['classes'] and actual == j['class_indices'], 'Fixed class mapping mismatch'
        assert sorted(set(y))==list(range(j['K']))
        for rd,rj in j['readers'].items():
            idx=rj['common_idx']; vals=[]; cms=[]; predictions=[]
            for seed in j['seeds']:
                hp=Path(rj['splits'][str(seed)]['layers'][idx]['head_path'])
                scores=MC.predict(hp,x[:,idx],device=device); pred=scores.argmax(1)
                _,_,te=masks(rs,seed)
                ba,cm=metrics(y[te],pred[te],j['K']); vals.append(ba); cms.append(cm)
                p=base/'fixed_predictions'/cond/rd/f'{seed}.npz'; p.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(p,scores=scores,prediction=pred,truth=y,split=np.array([r['splits'][str(seed)] for r in rs]),
                                    episode_id=np.array([r['episode_id'] for r in rs]),confusion_matrix=np.array(cm),
                                    head_path=str(hp),layer_idx=idx)
                predictions.append(str(p))
            result['cells'].append(dict(cond=cond,readout=rd,mode='fixed',layer=rj['common_layer'],idx=idx,
                test_balanced_accuracy_mean3=float(np.mean(vals)),test_balanced_accuracy_per_seed=vals,
                confusion_matrix=np.sum(np.array(cms),axis=0).tolist(),prediction_paths=predictions))
    write_json(base/'fixed.json',result)
    feature_diff(model,res,('normal',)+tuple(conditions))
    (base/'FIXED_DONE').write_text(time.strftime('%F %T')+'\nconditions='+','.join(conditions)+'\n')
    return result

def regression_anchor(model, rs, x, axis, out):
    sys.path.insert(0,str(MF.ROOT/'temporal_and_shape_controls/temporal_controls/readout'))
    import genesis_tc as GT
    import pkgbridge
    pkgbridge.LOG_DIR=T6/'material_readout/logs/pkgbridge'
    ns=GT.FL.pkg(); R=ns['R']
    night=MF.ROOT/'temporal_and_shape_controls/results/genesis_temporal/per_model'/model/'friction/normal'
    j=json.loads((night/f'layerwise_{model}.json').read_text())
    assert j['axis']==axis, (j['axis'],axis)
    records=[]; worst=0.
    for target in ('speed_mean','friction'):
        y=R.y_for(rs,target)
        for seed in SEEDS:
            _,_,te=R.split_masks(rs,seed)
            scores=GT.apply_heads(x,axis,night/'heads','friction',seed,target)
            np.savez_compressed(out/f'regression_{target}_{seed}.npz',**scores,truth=y,test=te)
            for rd in ('ridge','mlp'):
                values=[GT.r2(y[te],p[te]) for p in scores[rd]]
                old=[l[rd][str(seed)]['test_r2'] for l in j['per_layer'][target]]
                assert np.isfinite(values).all() and np.isfinite(old).all(), 'Nonfinite regression anchor'
                diff=float(np.max(np.abs(np.array(values)-old)))
                ci=j['selected'][target][rd]['common_idx']
                common_old=j['selected'][target][rd]['common_test_r2_per_seed'][SEEDS.index(seed)]
                assert np.isfinite(common_old)
                cd=abs(values[ci]-common_old); worst=max(worst,diff,cd)
                records.append(dict(target=target,seed=seed,readout=rd,common_layer=j['layer'][ci],
                                    common_now=values[ci],common_night=common_old,common_diff=cd,
                                    all_layer_max_abs_diff=diff,all_layer_now=values,all_layer_night=old))
    return dict(tolerance=1e-3,worst_abs_diff=worst,ok=worst<=1e-3,checks=records)

def anchor(model,res,device):
    ad=res/'per_model'/model/'anchor'; ad.mkdir(parents=True,exist_ok=True)
    for f in ('ANCHOR_OK','ANCHOR_FAIL'): (ad/f).unlink(missing_ok=True)
    rep=dict(model=model,window=MF.WINDOW[model],anchor_ok=False)
    try:
        rs=MF.rows('friction',MF.WINDOW[model],'anchor_normal')
        assert len(rs)==128
        x,axis=MF.load(model,MF.WINDOW[model],'anchor_normal',rs)
        rep['regression']=regression_anchor(model,rs,x,axis,ad)
        classes=sorted({float(r['friction']) for r in rs});assert len(classes)==4
        cr=[dict(r,material_idx=classes.index(float(r['friction'])),class_idx=classes.index(float(r['friction'])),
                 material=str(r['friction'])) for r in rs]
        rep['classification']=MC.classification_anchor(x,cr,axis,ad/'classification',device=device)
        rep['anchor_ok']=bool(rep['regression']['ok'] and rep['classification']['ok'])
    except Exception as exc:
        rep['error']=repr(exc);rep['traceback']=traceback.format_exc()
    write_json(ad/'anchor_check.json',rep)
    (ad/('ANCHOR_OK' if rep['anchor_ok'] else 'ANCHOR_FAIL')).write_text(json.dumps(rep,ensure_ascii=False,indent=2))
    print(json.dumps(rep,ensure_ascii=False),flush=True)
    if not rep['anchor_ok']: raise SystemExit(1)
    return rep

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',required=True,choices=list(MF.KIND))
    ap.add_argument('--stage',required=True,choices=['check','anchor','run','fixed'])
    ap.add_argument('--cond',choices=CONDS,default='normal')
    ap.add_argument('--conditions',help='Explicit subset for mock validation; production default is all conditions')
    ap.add_argument('--results-root',type=Path,default=DEFAULT_RES)
    ap.add_argument('--device',default='cuda',choices=['cuda','cpu'])
    a=ap.parse_args();res=a.results_root.resolve()
    allowed=(DEFAULT_RES.resolve(),(T6/'M').resolve())
    assert any(res==p or p in res.parents for p in allowed),res
    if a.stage=='anchor': return anchor(a.model,res,a.device)
    if a.stage=='run':return run(a.model,a.cond,res,a.device)
    cs=tuple(a.conditions.split(',')) if a.conditions else (CONDS if a.stage=='check' else CONDS[1:])
    assert all(c in CONDS for c in cs)
    if a.stage=='check':return check(a.model,res,cs)
    return fixed(a.model,res,a.device,cs)

if __name__=='__main__': main()
