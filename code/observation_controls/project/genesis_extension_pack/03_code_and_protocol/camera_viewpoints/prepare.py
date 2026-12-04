"""先锁机位、轨迹名单、旧头哈希和评价规则；不训练也不选新层。"""
from camera_common import *
from collections import Counter

def main():
    assert read(PARENT/'results/final_audit.json')['status']=='passed'
    assert not (ROOT/'protocol.json').exists(), '已有协议禁止静默改动'
    test_ids=set();heads=[];splits=[]
    for task,targets in R.TARGETS.items():
        for seed in SEEDS:
            rows=C.task_rows(task,seed);tr,va,te=R.split_masks(rows,seed)
            ids={r['episode_id'] for i,r in enumerate(rows) if te[i]};test_ids|=ids
            assert ids.isdisjoint({r['episode_id'] for i,r in enumerate(rows) if (tr|va)[i]})
            splits.append(dict(task=task,seed=seed,test_episode_ids=sorted(ids),groups=len({r['group'] for i,r in enumerate(rows) if te[i]})))
            for model in ['B','L']:
                for mode in MODES:
                    for target in targets:
                        path=C.result_dir(model,task,seed,mode)/target/'locked_head.npz'
                        heads.append(dict(model=model,task=task,seed=seed,mode=mode,target=target,path=str(path),sha=sha(path)))
    rows=[dict(r,cameras_new=camera_configs(r)) for r in C.records() if r['episode_id'] in test_ids]
    for row in rows:
        row['episode_dir'] = f"main/data/{row['task']}/{row['episode_id']}"
        row.pop('l_feature', None)
    dump(ROOT/'manifest.json',rows)
    protocol=dict(version='viewpoint-transfer-v1',sources={str(p):sha(p) for p in [
        PARENT/'manifest.json',PARENT/'protocol.json',PARENT/'extract_base.py',PARENT/'experiment_common.py',C.SOURCE/'generate.py']},
        manifest_sha=sha(ROOT/'manifest.json'),heads=heads,test_splits=splits,models=['B','L'],views=VIEWS,modes=MODES,
        new_angles=dict(yaw35='azimuth +35deg only',elev15='elevation +15deg only'),
        rendering='replay stored positions/quaternions at original times; no simulation step during capture; prefix only',
        original_replay_checks='each clip first/middle/last visible frame, RGB mean absolute error <=0.5 byte and mask IoU >=0.995',
        visibility='every original visible frame: target pixels>=35, border margin>=3; any fail stops scoring, no score-dependent filtering',
        outputs='world-coordinate labels kept unchanged; coordinate transfer distinguished from scalar-physics transfer',
        selection='all heads, preprocessing, layers, regularization fixed from 9.22; no target-view labels for fitting',
        statistics='1000 paired base-group bootstrap; overlapping seeds not independent',
        interpretation='new camera, not new physical trajectories nor unseen object test; original A test previously inspected')
    dump(ROOT/'protocol.json',protocol)
    report=dict(status='passed',unique_test_trajectories=len(rows),by_task=Counter(r['task'] for r in rows),
        new_renderings=len(rows)*len(VIEWS),locked_heads=len(heads),seeds=SEEDS,trajectory_split_preserved=True)
    dump(ROOT/'results/preflight.json',report);print(json.dumps(report),flush=True)
if __name__=='__main__':main()
