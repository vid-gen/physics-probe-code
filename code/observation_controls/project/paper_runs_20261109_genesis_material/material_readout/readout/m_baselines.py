"""Small CPU baselines, sharing exactly the material ridge/MLP classification protocol.
Only frames 0..31 are observed. Appearance: first-frame masked RGB moments and
5/50/95 percentiles. Motion: displacement, mean speed, stopping frame from states.
"""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[_name]='2'
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np

T6=Path(__file__).resolve().parents[2]
sys.dont_write_bytecode=True
sys.path.insert(0,str(T6/'material_readout/extract'))
sys.path.insert(0,str(T6/'material_readout/readout'))
import m_cls as MC

DEFAULT_MANIFEST=T6.parent/'genesis_material_pack/02_labels_and_splits/manifest_material.json'
SETS=('orig','yaw35','elev15','box','cylinder')
SEEDS=('91801','91802','91803')

def appearance(video):
    with np.load(video,allow_pickle=False) as z:
        rgb=z['rgb'][0].astype(np.float64)/255.
        mask=z['target_mask'][0].astype(bool)
    assert mask.any(), f'empty first-frame target: {video}'
    pixels=rgb[mask]
    return np.concatenate((pixels.mean(0),pixels.std(0),np.quantile(pixels,[.05,.5,.95],axis=0).ravel()))

def motion(states,fps=32.):
    with np.load(states,allow_pickle=False) as z:
        p=np.asarray(z['position'][:32],dtype=np.float64)
        if 'time' in z:
            t=np.asarray(z['time'][:32],dtype=np.float64)
        else: t=np.arange(len(p))/fps
    assert p.shape==(32,3) and t.shape==(32,) and np.all(np.diff(t)>0), f'bad observation states: {states}'
    step=np.linalg.norm(np.diff(p,axis=0),axis=1)
    speed=step/np.diff(t)
    peak=int(np.argmax(speed))
    stop=32
    for i in range(peak,len(speed)):
        if np.all(speed[i:]<=.01): stop=i+1;break
    return np.r_[p[-1]-p[0],step.sum()/(t[-1]-t[0]),float(stop)]

def write_csv(path,rows):
    keys=['baseline','set','readout','status','n_videos','n_groups','K','random_level','test_balanced_accuracy_mean3']+[f'test_balanced_accuracy_{s}' for s in SEEDS]+['val_balanced_accuracy_mean3','layer','result_path','error']
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest',type=Path,default=DEFAULT_MANIFEST)
    ap.add_argument('--results-root',type=Path,default=T6/'results/genesis_material')
    ap.add_argument('--sets',default=','.join(SETS))
    ap.add_argument('--features-only',action='store_true',help='Validate feature construction and write NPZ without fitting.')
    ap.add_argument('--feature-prefix',default='production',help='Subdirectory for temporary small baseline features (use mock for isolated checks).')
    a=ap.parse_args(); assert set(a.sets.split(','))<=set(SETS)
    assert a.feature_prefix and Path(a.feature_prefix).name==a.feature_prefix and a.feature_prefix not in ('.','..')
    import torch
    torch.set_num_threads(2)
    import mstore as MS
    out=a.results_root;out.mkdir(parents=True,exist_ok=True)
    records=[]; errors=[]
    for dataset in a.sets.split(','):
        try:
            rows=MS.material_rows(dataset,'w32',a.manifest)
            pixels=[];dynamics=[]
            for row in rows:
                video=Path(row['video_path'])
                pixels.append(appearance(video))
                dynamics.append(motion(video.parent/'states.npz',row['fps']))
            for name,xx in (('pixels',pixels),('motion',dynamics)):
                od=out/'baselines'/name/dataset;od.mkdir(parents=True,exist_ok=True)
                x=np.asarray(xx,dtype=np.float64)
                feature_dir=T6/'features/genesis_mat/baselines'/a.feature_prefix/dataset
                feature_dir.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(feature_dir/f'{name}.npz',x=x,episode_id=np.array([r['episode_id'] for r in rows]))
                if a.features_only: continue
                model=f'baseline_{name}'
                j=MC.run(x[:,None,:],rows,['L01'],od,model,device='cpu')
                for reader,rd in j['readers'].items():
                    idx=rd['common_idx']
                    rr=dict(baseline=name,set=dataset,readout=reader,status='完成',n_videos=len(rows),n_groups=len({r['group'] for r in rows}),K=j['K'],random_level=1/j['K'],
                            test_balanced_accuracy_mean3=rd['mean_test_balanced_accuracy'],val_balanced_accuracy_mean3=rd['mean_val_balanced_accuracy'],layer=rd['common_layer'],
                            result_path=str(od/f'layerwise_{model}.json'),error='')
                    rr.update({f'test_balanced_accuracy_{s}':rd['splits'][s]['layers'][idx]['test_balanced_accuracy'] for s in SEEDS})
                    records.append(rr)
        except Exception as exc:
            errors.append(f'{dataset}: {type(exc).__name__}: {exc}')
            for name in ('pixels','motion'):
                for reader in ('mlp','ridge'):
                    records.append(dict(baseline=name,set=dataset,readout=reader,status='未完成',error=errors[-1]))
    write_csv(out/'baselines.csv',records)
    (out/'baselines_protocol.json').write_text(json.dumps(dict(window='frames 0..31',appearance='frame0 masked RGB mean/std/q05/q50/q95, RGB normalized to [0,1]',
        motion='xyz displacement, path-length/elapsed-time mean speed, first prefix frame after peak with all following observed speed<=0.01m/s;32=not stopped',
        classifier='m_cls.run device=cpu; full default ridge/MLP grid and 3 grouped splits',errors=errors),ensure_ascii=False,indent=2)+'\n')
    print(f'baselines: {len(records)} rows, {len(errors)} sets failed')
    if errors: raise SystemExit('\n'.join(errors))

if __name__=='__main__': main()
