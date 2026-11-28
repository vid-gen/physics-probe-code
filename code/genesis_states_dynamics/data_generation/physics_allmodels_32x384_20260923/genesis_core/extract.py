"""(Original non-English docstring omitted in the public release.)"""
from comparison_common import *
import argparse, gc, hashlib
import torch
import torch.nn.functional as F

def load_encoder(model):
    core = load_module('matched_native_core', C.CORE)
    if model == 'VideoMAEv2-B':
        official = load_module('matched_official_videomaev2', REPO/'models/modeling_finetune.py')
        with core.empty_parameters():
            encoder = official.vit_base_patch16_224(img_size=224, all_frames=16,
                tubelet_size=2, num_classes=710, use_mean_pooling=True)
        payload = torch.load(WEIGHT, map_location='cpu', weights_only=True, mmap=True)
        encoder.load_state_dict(payload['module'], strict=True, assign=True)
        from position_adapter import adapt_position
        encoder.pos_embed = adapt_position(encoder.pos_embed, FRAMES, SIZE)
        encoder.patch_embed.img_size = (SIZE, SIZE)
        encoder.patch_embed.num_patches = TOKENS
        del payload
        encoder.eval().requires_grad_(False).to('cuda',dtype=torch.bfloat16)
    else:
        base = load_module('matched_old_encoder_loader', PARENT/'extract_base.py')
        encoder = base.load_encoder(model[-1],core)
        assert encoder.handle_nonsquare_inputs and encoder.use_rope
    assert len(encoder.blocks) == MODELS[model][0]
    assert not any(p.requires_grad for p in encoder.parameters())
    return encoder, core

def prepared(rgb, mask):
    ix = np.rint(np.linspace(0,len(rgb)-1,FRAMES)).astype('int64')
    x = torch.from_numpy(np.ascontiguousarray(rgb[ix])).permute(0,3,1,2).float()/255
    x = F.interpolate(x,size=(SIZE,SIZE),mode='bilinear',align_corners=False,antialias=True)
    m = torch.from_numpy(np.ascontiguousarray(mask[ix])).float()[:,None]
    m = F.interpolate(m,size=(SIZE,SIZE),mode='area')
    return x.permute(1,0,2,3)[None].cuda(), m[:,0].cuda(), ix

@torch.inference_mode()
def encode(encoder, core, model, rgb, mask, hidden_noise=False):
    x,m,ix = prepared(rgb,mask)
    mean = torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None,None]
    std = torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None,None]
    x = (x-mean)/std
    w = F.avg_pool3d(m[None,None],(2,16,16),(2,16,16)).flatten()
    tw = w.reshape(TEMPORAL,SPATIAL); assert tw[:TEMPORAL//2].sum()>0 and tw[TEMPORAL//2:].sum()>0
    values = {k:[] for k in ['target','global','delta']}
    def hook(_module,_inputs,output):
        z = (output[0] if isinstance(output,tuple) else output).float()[0]
        assert z.shape == (TOKENS,MODELS[model][1])
        values['target'].append(((z*w[:,None]).sum(0)/w.sum()).cpu().numpy())
        values['global'].append(z.mean(0).cpu().numpy())
        t = z.reshape(TEMPORAL,SPATIAL,-1)
        early = (t[:TEMPORAL//2]*tw[:TEMPORAL//2,:,None]).sum((0,1))/tw[:TEMPORAL//2].sum()
        late = (t[TEMPORAL//2:]*tw[TEMPORAL//2:,:,None]).sum((0,1))/tw[TEMPORAL//2:].sum()
        values['delta'].append((late-early).cpu().numpy())
    handles = [b.register_forward_hook(hook) for b in encoder.blocks]
    try:
        with torch.autocast('cuda',dtype=torch.bfloat16):
            if model == 'VideoMAEv2-B':
                encoder.forward_features(x)
            else:
                full = torch.zeros((1,3,64,SIZE,SIZE),device=x.device,dtype=x.dtype)
                full[:,:,:FRAMES] = x
                if hidden_noise:
                    generator = torch.Generator(device='cuda').manual_seed(923)
                    full[:,:,FRAMES:] = torch.randn(full[:,:,FRAMES:].shape,device='cuda',generator=generator)
                visible,_ = core.make_masks(prefix=FRAMES,frames=64,resolution=SIZE,device='cuda')
                assert visible.shape == (1,TOKENS)
                encoder(full,masks=[visible])
    finally:
        for h in handles: h.remove()
    result = {k:np.stack(v) for k,v in values.items()}
    assert all(v.shape == MODELS[model] and np.isfinite(v).all() for v in result.values())
    return result

def load_visible(row,view):
    path = video_path(row,view)
    if view == 'original':
        _,h = C.verified_video(path.parent); 
    else:
        meta = read(path.parent/'complete.json'); h = sha(path)
        assert meta['visibility_passed']
    with np.load(path,allow_pickle=False) as d:
        c = row['prefix_frames']
        assert (c < len(d['rgb'])) if view == 'original' else (c == len(d['rgb']))
        return d['rgb'][:c].copy(),d['target_mask'][:c].copy(),h

def main():
    ap = argparse.ArgumentParser();ap.add_argument('--model',choices=MODELS,required=True)
    ap.add_argument('--view',choices=VIEWS,default='original');ap.add_argument('--smoke',action='store_true')
    args = ap.parse_args();check_protocol()
    if not args.smoke:
        assert read(ROOT/'results'/f'smoke_{args.model}.json')['status']=='passed'
    encoder,core = load_encoder(args.model)
    pp = ROOT/'results'/f'feature_protocol_{args.model}.json'
    proto = dict(model=args.model,frames=FRAMES,size=SIZE,shape=MODELS[args.model],
        checkpoint_sha=sha(checkpoint(args.model)),protocol_sha=sha(ROOT/'protocol.json'),script_sha=sha(__file__),
        pooling='target,global,delta after every block',frozen=True)
    proto['shape'] = list(proto['shape'])
    if pp.exists(): assert read(pp)==proto
    else: dump(pp,proto)
    psha = sha(pp);rows = records() if args.view=='original' else camera_records()
    if args.smoke:
        assert args.view=='original'
        rows = [next(r for r in rows if r['task']==t and R.split_value(r,SEEDS[0])=='train') for t in R.TARGETS]
    cp = ROOT/'results'/f'isolation_{args.model}_{args.view}.json'
    checks = read(cp)['checks'] if cp.exists() else []; audited = {r['task'] for r in checks}
    cache={};start=time.time()
    for i,row in enumerate(rows):
        path = feature_path(row,args.model,args.view)
        if path.exists() and not args.smoke:
            with np.load(path) as d:
                assert str(d['protocol_sha'])==psha and str(d['episode_id'])==row['episode_id']
            continue
        rgb,mask,vsha = load_visible(row,args.view)
        ordered = encode(encoder,core,args.model,rgb,mask)
        values = {'ordered_'+k:v for k,v in ordered.items()}
        if row['task'] not in audited or args.smoke:
            fake = np.concatenate([rgb,np.random.default_rng(923).integers(0,256,rgb[:2].shape,dtype='uint8')])
            fake_mask = np.concatenate([mask,mask[:2]])
            changed = encode(encoder,core,args.model,fake[:row['prefix_frames']],fake_mask[:row['prefix_frames']],True)
            errors={k:float(abs(ordered[k]-changed[k]).max()) for k in ordered}
            assert all(v==0 for v in errors.values()),errors
            if row['task'] not in audited:
                checks.append(dict(task=row['task'],episode_id=row['episode_id'],view=args.view,errors=errors,
                    test='discard synthetic appended future; additionally randomize masked VJEPA future slots'))
                audited.add(row['task']);dump(cp,dict(status='passed',checks=checks))
        for mode,j in ([('static',0),('terminal',len(rgb)-1)] if args.view=='original' else [('terminal',len(rgb)-1)]):
            k = hashlib.sha256(rgb[j].tobytes()+mask[j].tobytes()).hexdigest()
            if k not in cache: cache[k]=encode(encoder,core,args.model,rgb[j:j+1],mask[j:j+1])
            values.update({mode+'_'+name:v for name,v in cache[k].items()})
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,**values,episode_id=row['episode_id'],view=args.view,
            prefix_frames=row['prefix_frames'],video_sha=vsha,protocol_sha=psha)
        tmp.replace(path)
        if len(cache)>128: cache.clear()
        if i%16==0 or i==len(rows)-1:
            state('smoke' if args.smoke else 'features',model=args.model,view=args.view,done=i+1,total=len(rows),seconds=time.time()-start)
            print(read(ROOT/'job_state.json'),flush=True)
    assert set(R.TARGETS)<=audited
    suffix=f'smoke_{args.model}.json' if args.smoke else f'features_{args.model}_{args.view}.json'
    dump(ROOT/'results'/suffix,dict(status='passed',count=len(rows),seconds=time.time()-start,protocol_sha=psha,
        layers=MODELS[args.model][0],future_isolation_tasks=sorted(audited),maximum_cuda_memory=int(torch.cuda.max_memory_allocated())))
    del encoder;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':main()
