#!/usr/bin/env python3
"""Fixed-shape, cache-only SSV2 extraction; labels never enter model adapters."""
from __future__ import annotations
import argparse
import csv
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid
import zipfile

os.environ['OMP_NUM_THREADS'] = '4'
os.environ['MKL_NUM_THREADS'] = '4'
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
sys.dont_write_bytecode = True
P = Path(os.environ.get('SSV2_PROJECT_ROOT', '.'))
ROOT = P.parent
OUT = Path(os.environ.get('OUTPUT_ROOT', './outputs')) / 'features/ssv2'
HERE = Path(__file__).resolve().parent
C = Path(os.environ.get('PROBE_REPO', 'probe_repo'))
os.environ.setdefault('MASS_PROBE_ROOT', str(ROOT))
for p in [C/'src', C/'scripts/genesis/ew', C/'scripts/genesis/ev', C/'scripts/genesis/E-C', P/'code/extract']:
    sys.path.insert(0, str(p))
sys.path.insert(0, str(HERE))
ROWS = {
    'wan21_1p3b': ('wan_adapter', 'spins_wan', 33, 30, 1536),
    'wan21_14b': ('wan14_adapter', 'spins_wan', 33, 40, 5120),
    'wow_1p3b_mask0': ('wan_adapter', 'wow_probe', 33, 30, 1536),
    'wow_1p3b_i2v': ('wan_adapter', 'wow_probe', 33, 30, 1536),
    'cosmos25_2b_post': ('cosmos_adapter', 'cosmos_probe', 33, 28, 2048),
    'cogvx_2b': ('cog_adapter', 'cogvx_probe', 33, 30, 1920),
    'wanvae_latent': ('wan_adapter', 'spins_wan', 33, 1, 16),
    'vjepa21_vitG': ('vjepa_adapter', 'vjepa_probe', 32, 48, 1664),
    'vjepa2_vitg_384': ('vjepa_adapter', 'vjepa_probe', 32, 40, 1408),
    'ltx25_22b': ('ltx_ssv2_adapter', 'ltx25_probe', 33, 48, 4096),
}
STOP = False

def stopping(signum, _frame):
    global STOP
    STOP = True


def emit(event, **kw):
    print(json.dumps(dict(event=event, **kw), sort_keys=True), flush=True)


def protocol(row):
    module, env, frames, count, dim = ROWS[row]
    diffusion = frames == 33 and row != 'wanvae_latent'
    layers = ['vae.latent'] if row == 'wanvae_latent' else [f'blocks.{i}' for i in range(count)]
    sigmas = ['t255', 't671'] if diffusion else []
    proto = dict(version='ssv2-F1-v1', row=row, input_frames=frames,
                 input_shape=[frames, 3, 384, 384], cache_shape=[frames,384,384,3],
                 resolution=[384,384], layers=layers, layer_count=count, dim=dim,
                 sigmas=sigmas, sigma_values=[0.255,0.671] if diffusion else [],
                 noise_seeds=[1000] if diffusion else [], K=1 if diffusion else None,
                 temporal_length=(5 if row == 'ltx25_22b' else 9) if frames == 33 else 16,
                 sigma_axis='diffusion sigma' if diffusion else 'singleton; no noise/sigma',
                 pooling_version='fp32-spatial-mean_grid4-rowmajor-v1', dtype='float16',
                 input_range=[0,1], input_dtype='float32', input_color='RGB',
                 source_sampling='D1 linspace resampling, short clips repeat frames; square resize, no crop',
                 adapter_sha256=hashlib.sha256(next(d/(module+'.py') for d in (HERE, P/'code/extract') if (d/(module+'.py')).exists()).read_bytes()).hexdigest())
    digest = hashlib.sha256(json.dumps(proto,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return proto, digest


def validate(arrays, proto):
    import numpy as np
    l,s,t,d = proto['layer_count'], max(1,len(proto['sigmas'])), proto['temporal_length'],proto['dim']
    expected = {'feat_global':(l,s,t,d), 'feat_grid4':(l,s,t,16,d)}
    for key, shape in expected.items():
        a = arrays[key]
        if a.shape != shape or a.dtype != np.float16 or not np.isfinite(a).all():
            raise ValueError(f'{key}: expected {shape}/float16/finite, got {a.shape}/{a.dtype}')


def complete(path, proto, digest):
    import numpy as np
    if not path.exists():
        return False
    try:
        with np.load(path,allow_pickle=False) as z:
            if set(z.files) != {'feat_global','feat_grid4','meta_json'}:
                return False
            if json.loads(str(z['meta_json']))['protocol_hash'] != digest:
                return False
            validate(z,proto)
        return True
    except (OSError,ValueError,KeyError,EOFError,zipfile.BadZipFile):
        return False


def atomic_save(path, arrays, meta):
    import numpy as np
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_name(path.name+f'.tmp.{os.getpid()}')
    try:
        with tmp.open('wb') as f:
            np.savez(f,**arrays,meta_json=np.array(json.dumps(meta,sort_keys=True)))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def temperature_guard(device_uuid):
    gpu_uuid = 'GPU-'+str(uuid.UUID(str(device_uuid).removeprefix('GPU-')))
    while not STOP:
        result = subprocess.run(['nvidia-smi','-i',gpu_uuid,'--query-gpu=uuid,temperature.gpu',
                                 '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10,check=True)
        actual, temp = result.stdout.strip().split(',')
        assert actual.strip() == gpu_uuid
        temp = int(temp.strip())
        emit('GPU_TEMPERATURE',gpu_uuid=gpu_uuid,temperature=temp)
        if temp < 85:
            return
        emit('HOT_GPU',gpu_uuid=gpu_uuid,seconds=60)
        for _ in range(60):
            if STOP:
                return
            time.sleep(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--row',choices=ROWS,required=True)
    ap.add_argument('--shard',default='0/1')
    ap.add_argument('--device',default='cuda')
    ap.add_argument('--smoke',action='store_true',help='first five IDs, isolated features/_smoke outputs')
    ap.add_argument('--check-only',action='store_true')
    args = ap.parse_args()
    i,n = map(int,args.shard.split('/'))
    if not 0 <= i < n:
        raise ValueError('shard must be zero-based i/n')
    manifest = P/'data/splits.csv'
    with manifest.open(newline='') as f:
        ids = [r['id'] for r in csv.DictReader(f)]
    assert len(ids) == 2320 and len(set(ids)) == len(ids)
    assert all(ident.isdigit() for ident in ids)
    ids = ids[:5] if args.smoke else ids[i*len(ids)//n:(i+1)*len(ids)//n]
    if args.smoke and args.shard != '0/1':
        raise ValueError('smoke uses first five IDs without sharding')
    proto,digest = protocol(args.row)
    with (P/'data/manifest.csv').open(newline='') as f:
        FPS = {r['id']: float(r['fps'])*32/max(1, int(r['frames'])-1) for r in csv.DictReader(f)}
    out = OUT/('_smoke' if args.smoke else '')/args.row
    import numpy as np
    pending = [ident for ident in ids if not complete(out/(ident+'.npz'),proto,digest)]
    emit('START',row=args.row,shard=args.shard,pid=os.getpid(),selected=len(ids),pending=len(pending),protocol=proto,protocol_hash=digest)
    if args.check_only:
        emit('CHECK',passed=not pending,missing_or_invalid=pending)
        return int(bool(pending))
    if not pending:
        emit('COMPLETE',skipped=len(ids),model_loaded=False)
        return 0
    frames = proto['input_frames']
    frames_dir = P/'data'/f'frames{frames}'
    if not (P/'tasks/D1_data/report.md').exists() or len(list((P/'data/frames33').glob('*.npy'))) != 2320:
        raise RuntimeError('D1 readiness gate: 2320 frames33 files and tasks/D1_data/report.md required')
    for ident in pending:
        a = np.load(frames_dir/(ident+'.npy'),mmap_mode='r',allow_pickle=False)
        assert a.shape == (frames,384,384,3) and a.dtype == np.uint8, (ident,a.shape,a.dtype)
        del a
    pid_dir = Path(os.environ.get('OUTPUT_ROOT', './outputs')) / 'logs/pids'
    pid_dir.mkdir(parents=True,exist_ok=True)
    tag = args.row+'_'+args.shard.replace('/','of')+('_smoke' if args.smoke else '')
    lock = (pid_dir/(tag+'.lock')).open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pidfile = pid_dir/(tag+'.pid')
    pidfile.write_text(str(os.getpid())+'\n')
    signal.signal(signal.SIGTERM,stopping)
    signal.signal(signal.SIGINT,stopping)
    try:
        import torch
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        device = torch.device(args.device)
        if device.type != 'cuda':
            raise ValueError('GPU extraction requires --device cuda[:index]')
        if device.index is None:
            device = torch.device('cuda', torch.cuda.current_device())
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        module = importlib.import_module(ROWS[args.row][0])
        adapter = module.Adapter(args.row,device=str(device),frames=frames)
        torch.cuda.synchronize(device)
        load_seconds = time.perf_counter()-start
        load_peak = torch.cuda.max_memory_allocated(device)/2**30
        assert list(adapter.layers) == proto['layers']
        assert list(adapter.sigmas) == proto['sigmas'] and adapter.dim == proto['dim']
        description = adapter.describe()
        emit('MODEL_READY',load_seconds=load_seconds,load_peak_allocated_GiB=load_peak,description=description)
        manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
        for ident in pending:
            if STOP:
                break
            start = time.perf_counter()
            raw = np.load(frames_dir/(ident+'.npy'),allow_pickle=False)
            assert raw.shape == (frames,384,384,3) and raw.dtype == np.uint8
            cache_sha = hashlib.sha256(raw.tobytes()).hexdigest()
            x = torch.from_numpy(raw).permute(0,3,1,2).float().div_(255).contiguous()
            if args.row == 'ltx25_22b':
                adapter.fps = FPS[ident]
            assert tuple(x.shape) == tuple(proto['input_shape']) and x.dtype == torch.float32
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
            compute_start = time.perf_counter()
            arrays = adapter.extract(x)
            torch.cuda.synchronize(device)
            compute_seconds = time.perf_counter()-compute_start
            assert set(arrays) == {'feat_global','feat_grid4'}
            validate(arrays,proto)
            measurement = dict(load_seconds=load_seconds,load_peak_allocated_GiB=load_peak,
                               compute_seconds=compute_seconds,seconds_before_write=time.perf_counter()-start,
                               peak_allocated_GiB=torch.cuda.max_memory_allocated(device)/2**30,
                               shapes={k:list(v.shape) for k,v in arrays.items()})
            meta = dict(protocol=proto,protocol_hash=digest,row=args.row,id=ident,
                        input_frames=frames,input_shape=proto['input_shape'],layer_count=proto['layer_count'],
                        layers=proto['layers'],sigmas=proto['sigmas'],noise_seeds=proto['noise_seeds'],
                        manifest_sha256=manifest_sha,cache_rgb_sha256=cache_sha,
                        model_description=description,measurement=measurement)
            atomic_save(out/(ident+'.npz'),arrays,meta)
            emit('CLIP',row=args.row,id=ident,total_seconds=time.perf_counter()-start,**measurement)
            del arrays,x,raw
            if not STOP:
                temperature_guard(torch.cuda.get_device_properties(device).uuid)
        emit('STOPPED' if STOP else 'COMPLETE',row=args.row)
        return 143 if STOP else 0
    finally:
        if pidfile.exists() and pidfile.read_text().strip() == str(os.getpid()):
            pidfile.unlink()
        fcntl.flock(lock,fcntl.LOCK_UN)
        lock.close()

if __name__ == '__main__':
    raise SystemExit(main())
