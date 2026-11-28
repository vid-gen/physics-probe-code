"""(Original non-English docstring omitted in the public release.)"""
from common import *

def build_plan():
    old=[r for r in json.loads((SOURCE/'plan.json').read_text()) if r['task']=='direction']
    template={r['branch']:r for r in old if r['group'].endswith('g000')}
    assert len(template)==4
    result=[]
    for g in range(32):
        angle=float(9.375+11.25*g)
        for b,speed in enumerate([.73,1.02,1.31,1.60]):
            r=dict(template[b]);r.update(group=f'fresh18_direction_g{g:03}',group_index=g,
                trajectory_id=f'fresh18_direction_g{g:03}_b{b}',direction=angle,speed=speed,concept=angle,
                source_protocol='posthoc_fresh_angle_confirmation_only',split='test')
            for seed in SEEDS:r[f'split_{seed}']='test'
            r['splits']={str(seed):'test' for seed in SEEDS}
            r.update(episode_id=r['trajectory_id']+'_camera_a_blue',camera_id='camera_a',color='blue')
            result.append(r)
    return result

def build_lock():
    heads=[]
    for directory in sorted((SOURCE/'results/readouts').glob('direction_*')):
        for summary_path in sorted(directory.glob('*/summary.json')):
            summary=json.loads(summary_path.read_text());assert summary['status']=='complete'
            head=summary_path.with_name('locked_head.npz');prediction=summary_path.with_name('predictions.npz')
            heads.append(dict(task='direction',target=summary['target'],seed=summary['seed'],space=summary['space'],
                mode=summary['mode'],setting=summary['setting'],head_kind=summary['head_kind'],
                head_path=str(head),head_sha=sha(head),summary_path=str(summary_path),summary_sha=sha(summary_path),
                old_predictions_path=str(prediction),old_predictions_sha=sha(prediction)))
    assert len(heads)==72,len(heads)
    assert len({(h['target'],h['seed'],h['space'],h['mode']) for h in heads})==72
    assert {h['target'] for h in heads}=={'direction','speed_mean','future_displacement'}
    files=[SOURCE/name for name in ['generate.py','extract.py','feature_integrity.py','labels.py','probe_math.py','plan.json','view_plan.json',
                                  'results/feature_protocol.json','results/readout_protocol.json']]+[CORE]
    fp=json.loads((SOURCE/'results/feature_protocol.json').read_text())
    actual=sha(MODEL);
    return dict(heads=heads,head_count=72,source_files=[dict(path=str(p),sha=sha(p)) for p in files],
        model_path=str(MODEL),model_sha=actual,source_dataset=str(SOURCE_DATA),new_dataset=str(DATA),
        frozen_before_new_generation=True,no_training=True,no_layer_selection=True)

def main():
    assert ROOT!=SOURCE and DATA!=SOURCE_DATA
    data=build_plan();ROOT.mkdir(parents=True,exist_ok=True);DATA.mkdir(parents=True,exist_ok=True)
    for name in ['plan.json','view_plan.json']:
        path=ROOT/name
        if path.exists():assert json.loads(path.read_text())==data
        else:dump(path,data)
    lockpath=ROOT/'source_heads.lock.json'
    if lockpath.exists():lock=verify_sources(include_model=True)
    else:
        assert not list(DATA.glob('episodes/*/complete.json')),'必须先锁头，再生成'
        lock=build_lock();dump(lockpath,lock)
    oldangles={r['direction'] for r in json.loads((SOURCE/'plan.json').read_text()) if r['task']=='direction'}
    assert not {r['direction'] for r in data}&oldangles
    dump(ROOT/'counts.json',dict(videos=128,new_directions=32,branches_per_direction=4,all_test=True,
        source_heads=72,plan_sha=sha(ROOT/'plan.json'),source_lock_sha=sha(lockpath),
        protocol_sha=sha(ROOT/'PROTOCOL.md'),posthoc_fresh_collection=True,fixed_camera_color=True))
    status('ready_no_generation_started',videos=128,heads=72)
    print(json.dumps(dict(status='locked',videos=128,heads=72,new_angles=32)),flush=True)

if __name__=='__main__':main()
