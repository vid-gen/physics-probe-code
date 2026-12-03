"""新机位逐层特征；复用已复现的官方B/L接口，仅传入观察前缀。"""
from camera_common import *
import argparse,gc
import torch

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',choices=['B','L'],required=True);args=ap.parse_args()
    assert read(ROOT/'results/render_complete.json')['status']=='passed'
    base=load_module('camera_feature_base',PARENT/'extract_base.py')
    core=load_module('camera_native_core',C.CORE)
    encoder=base.load_encoder(args.model,core)
    proto=dict(model=args.model,checkpoint_sha=sha(C.checkpoint(args.model)),manifest_sha=sha(ROOT/'manifest.json'),
        protocol_sha=sha(ROOT/'protocol.json'),implementation_sha=sha(__file__),base_implementation_sha=sha(PARENT/'extract_base.py'),
        modes=['ordered','terminal'],pooling=['target','global','delta'],frozen=True,visible_input_frames=32,
        layers=C.MODELS[args.model][0],width=C.MODELS[args.model][1],no_hidden_future_input=True)
    pp=ROOT/'results'/f'feature_protocol_{args.model}.json'
    if pp.exists():assert read(pp)==proto
    else:dump(pp,proto)
    psha=sha(pp);cp=ROOT/'results'/f'future_isolation_{args.model}.json'
    checks=read(cp)['checks'] if cp.exists() else [];audited={(r['task'],r['view']) for r in checks}
    items=[(r,v) for r in records() for v in VIEWS];started=time.time()
    for i,(row,view) in enumerate(items):
        path=feature_path(args.model,row,view);ep=ep_path(row,view);meta=read(ep/'complete.json')
        assert meta['visibility_passed']
        if path.exists():
            with np.load(path) as d:assert str(d['protocol_sha'])==psha and str(d['video_sha'])==meta['video_sha']
            continue
        with np.load(ep/'video.npz') as d:rgb=d['rgb'];mask=d['target_mask']
        assert len(rgb)==row['prefix_frames']
        out=base.encode(core,encoder,rgb,mask);values={'ordered_'+k:v for k,v in out.items()}
        if (row['task'],view) not in audited:
            noisy=base.encode(core,encoder,rgb,mask,True)
            err={k:float(abs(out[k]-noisy[k]).max()) for k in out};assert all(v==0 for v in err.values())
            checks.append(dict(task=row['task'],view=view,episode_id=row['episode_id'],errors=err))
            audited.add((row['task'],view));dump(cp,dict(status='passed',checks=checks))
        values.update({'terminal_'+k:v for k,v in base.encode(core,encoder,rgb[-1:],mask[-1:]).items()})
        assert all(v.shape==C.MODELS[args.model][:2] and np.isfinite(v).all() for v in values.values())
        path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,**values,episode_id=row['episode_id'],view=view,video_sha=meta['video_sha'],
            protocol_sha=psha,prefix_frames=row['prefix_frames']);tmp.replace(path)
        if i%16==0 or i==len(items)-1:
            state('features',model=args.model,done=i+1,total=len(items),seconds=time.time()-started)
            print(json.dumps(read(ROOT/'job_state.json')),flush=True)
    assert len(audited)==len(R.TARGETS)*2
    dump(ROOT/'results'/f'feature_complete_{args.model}.json',dict(status='passed',model=args.model,
        count=len(items),protocol_sha=psha,seconds=time.time()-started,isolation_checks=len(audited)))
    del encoder;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':main()
