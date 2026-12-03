"""(Original non-English docstring omitted in the public release.)"""
from comparison_common import *
import json

def main():
    assert read(PARENT / 'job_state.json')['status'] in ('complete','completed')
    assert read(PARENT / 'results/final_audit.json')['status'] == 'passed'
    assert read(CAMERA / 'results/final_audit.json')['status'] == 'passed'
    old = read(PARENT / 'protocol.json')
    rows = C.records(); cams = read(CAMERA / 'manifest.json')
    assert len({r['trajectory_id'] for r in rows}) == len(rows)
    selected = set(); counts = []
    for task in R.TARGETS:
        rr = [r for r in rows if r['task'] == task]
        for seed in SEEDS:
            masks = R.split_masks(rr, seed)
            selected.update(r['episode_id'] for r, yes in zip(rr, masks[2]) if yes)
            counts.append(dict(task=task, seed=seed, counts={name: dict(videos=int(mask.sum()),
                groups=len({r['group'] for r, yes in zip(rr, mask) if yes}))
                for name, mask in zip(['train','val','test'], masks)}))
    assert selected == {r['episode_id'] for r in cams}
    for model in MODELS: assert checkpoint(model).is_file()
    dump(ROOT / 'manifest.json', rows); dump(ROOT / 'camera_manifest.json', cams)
    source_paths = [PARENT/'manifest.json', PARENT/'protocol.json', PARENT/'interventions.py',
        PARENT/'experiment_common.py', PARENT/'extract_base.py', CAMERA/'manifest.json',
        CAMERA/'protocol.json', CAMERA/'evaluate.py', C.SOURCE/'readouts.py', C.SOURCE/'probe_math.py',
        C.SOURCE/'feature_integrity.py', C.CORE, WORK/'physics_extra_interventions_20260918/edit_math.py']
    source_paths += list(ROOT.glob('*.py'))
    protocol = dict(version='vjepa-matched32x384-v1',
        manifest_sha=sha(ROOT/'manifest.json'), camera_manifest_sha=sha(ROOT/'camera_manifest.json'),
        sources={str(p):sha(p) for p in source_paths}, models=MODELS,
        checkpoints={m:dict(path=str(checkpoint(m)),sha=sha(checkpoint(m))) for m in MODELS},
        frames=FRAMES, size=SIZE, sampling='rint(linspace(0,prefix_frames-1,32)); same physical time span',
        resize='bilinear RGB with antialias; area coverage masks; no crop',
        normalization=dict(mean=[.485,.456,.406],std=[.229,.224,.225]),
        vjepa_position='official RoPE interpolation; 64-frame layout at 384; keep only first 16*24*24 tokens before attention',
        seeds=SEEDS, targets=R.TARGETS, counts=counts, views=VIEWS,
        modes_original=['ordered','static','terminal','global'], modes_camera=['ordered','terminal','global'],
        pooling='post-block pre-output-norm tokens: target coverage mean; global mean; direction late-minus-early',
        probe='train-only standardization/PCA16; validation alpha then layer; train+val refit; all layers reported',
        alphas=M.ALPHAS, bootstrap=1000, model_selection='no test-based tuning',
        crosscamera='each model own newly locked original-view head; no refit or calibration on new views',
        edits='same 9.22 rank1 LEACE, dev only, fixed future head; 100 random controls of each kind',
        comparison_limit='Frozen pretrained systems differ in data, objective, distillation and positional encoding; not objective causal isolation',
        old_protocol_limit='Old 16x224 and prior 32x384 scores kept; primary ranks use this fresh matched run only',
        exclusion='No historical suspect splits; no new generation; no native future predictor or IntPhys2 claims')
    p = ROOT / 'protocol.json'
    if p.exists():
        saved = read(p)
        if 'archive_protocol_sha' in saved:
            # The public snapshot retains the settings and checkpoint identities of the paper models.
            # Source and checkpoint paths describe the original extraction environment.
            current = {k: v for k, v in protocol.items() if k not in ('sources', 'checkpoints')}
            current = json.loads(json.dumps(current))
            assert all(saved[k] == v for k, v in current.items())
            assert {m: v['sha'] for m, v in saved['checkpoints'].items()} == {
                m: v['sha'] for m, v in protocol['checkpoints'].items()
            }
        else:
            assert saved == protocol
    else:
        dump(p, protocol)
    dump(ROOT/'results/preflight.json',dict(status='passed',videos=len(rows),camera_trajectories=len(cams),
        new_camera_videos=2*len(cams),targets=sum(map(len,R.TARGETS.values())),counts=counts))
    print(read(ROOT/'results/preflight.json'),flush=True)

if __name__ == '__main__': main()
