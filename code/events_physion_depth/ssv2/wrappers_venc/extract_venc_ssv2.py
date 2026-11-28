#!/usr/bin/env python3
"""SSv2 collision: extract per-layer pooled features through the shared venc adapter.

Input : ROOT/ssv2_collision_probe/data/frames32/<id>.npy  uint8 (32,384,384,3)  (same cache as the old pipeline)
Output: ROOT/features_venc/ssv2/<ckpt_id>/<id>.npz with
        feat_global fp16 (L,1,T',D)      = spatial mean of each block's token grid (fp32 mean)
        feat_grid4  fp16 (L,1,T',16,D)   = 4x4 row-major cell means (exact blocks when h,w % 4 == 0,
                                           else torch adaptive_avg_pool2d -> 4x4)
        meta_json   (protocol + protocol_hash, readable by ssv2_collision_probe/code/readout/features.py)
Idempotent (complete files are skipped), atomic per-clip writes, SIGTERM finishes the current clip.
Labels never enter this script: only the `id` column of splits.csv is read (plus `set` for --split).
"""
from __future__ import annotations
import argparse
import csv
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import signal
import sys
import time
import zipfile

os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
VE_CODE = HERE.parent
ROOT = Path(os.environ.get('PROJECT_ROOT', '.'))
SP = Path(os.environ.get('SSV2_PROJECT_ROOT', '.'))
FRAMES_DIR = SP / 'data/frames32'
SPLITS = SP / 'data/splits.csv'
OUT_ROOT = Path(os.environ.get('OUTPUT_ROOT', './outputs')) / 'features/ssv2'
N_FRAMES, RES = 32, 384
POOL_VERSION = 'fp32-spatial-mean_grid4-rowmajor-v1+adaptive4x4-if-nondivisible'
VOLATILE_SPEC_KEYS = ('load_info', 'load_seconds')
STOP = False


def _stop(signum, _frame):
    global STOP
    STOP = True


def emit(event, **kw):
    print(json.dumps(dict(event=event, time=time.strftime('%H:%M:%S'), **kw), sort_keys=True, default=str), flush=True)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


def layer_names(spec):
    names = spec.get('layer_names')
    if names:
        assert len(names) == spec['n_layers'], (len(names), spec['n_layers'])
        return [str(n) for n in names]
    return [f'layer.{i}' for i in range(spec['n_layers'])]


def protocol(spec):
    """Hash covers everything that defines the feature values (not code shas, which go to meta)."""
    stable = {k: v for k, v in spec.items() if k not in VOLATILE_SPEC_KEYS}
    proto = dict(version='ssv2-venc-v1', experiment='ssv2_collision', ckpt_id=spec['ckpt_id'],
                 spec=jsonable(stable), layers=layer_names(spec), layer_count=int(spec['n_layers']),
                 dim=int(spec['dim']), sigmas=[], sigma_axis='singleton; no noise/sigma',
                 input_frames=N_FRAMES, cache_shape=[N_FRAMES, RES, RES, 3], input_dtype='uint8',
                 input_color='RGB', frames_source=str(FRAMES_DIR),
                 source_sampling='D1 rint(linspace) to 32 frames, short clips repeat frames; '
                                 'square INTER_AREA resize to 384, no crop (identical cache to old rows)',
                 model_side_preprocessing='venc adapter: model normalization and resize/pad per spec.input_res',
                 pooling_version=POOL_VERSION, dtype='float16')
    digest = hashlib.sha256(json.dumps(proto, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return proto, digest


def pool_layer(z, torch):
    """z: (T',h,w,D) tensor -> (global (T',D), grid4 (T',16,D)) fp32."""
    import torch.nn.functional as F
    if z.ndim != 4:
        raise ValueError(f'expected (T,h,w,D), got {tuple(z.shape)}')
    z = z.float()
    t, h, w, d = z.shape
    g = z.mean(dim=(1, 2))
    if h % 4 == 0 and w % 4 == 0:
        grid = z.reshape(t, 4, h // 4, 4, w // 4, d).mean(dim=(2, 4)).reshape(t, 16, d)
    else:
        grid = F.adaptive_avg_pool2d(z.permute(0, 3, 1, 2), 4).permute(0, 2, 3, 1).reshape(t, 16, d)
    return g, grid


def validate_arrays(arrays, L, D, T=None):
    import numpy as np
    g, q = arrays['feat_global'], arrays['feat_grid4']
    if g.ndim != 4 or g.shape[0] != L or g.shape[1] != 1 or g.shape[3] != D:
        raise ValueError(f'feat_global shape {g.shape}, expected ({L},1,T,{D})')
    if T is not None and g.shape[2] != T:
        raise ValueError(f"T'={g.shape[2]} differs from {T}")
    if q.shape != (*g.shape[:3], 16, D):
        raise ValueError(f'feat_grid4 shape {q.shape}')
    for a in (g, q):
        if a.dtype != np.float16 or not np.isfinite(a).all():
            raise ValueError('expected finite float16')


def complete(path, digest, L, D):
    import numpy as np
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as z:
            if set(z.files) != {'feat_global', 'feat_grid4', 'meta_json'}:
                return False
            if json.loads(str(z['meta_json']))['protocol_hash'] != digest:
                return False
            validate_arrays({k: z[k] for k in ('feat_global', 'feat_grid4')}, L, D)
        return True
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return False


def atomic_save(path, arrays, meta):
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    try:
        with tmp.open('wb') as f:
            np.savez(f, **arrays, meta_json=np.array(json.dumps(meta, sort_keys=True)))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def sha_tree(d):
    d = Path(d)
    if not d.exists():
        return None
    h = hashlib.sha256()
    for f in sorted(d.rglob('*.py')):
        if '__pycache__' in f.parts:
            continue
        h.update(str(f.relative_to(d)).encode()); h.update(f.read_bytes())
    return h.hexdigest()


def select_ids(args):
    with SPLITS.open(newline='') as f:
        rows = [(r['id'], r['set']) for r in csv.DictReader(f)]
    assert len(rows) == 2320 and len({i for i, _ in rows}) == 2320
    ids = [i for i, s in rows if args.split in (None, s)]
    if args.ids_file:
        keep = set(Path(args.ids_file).read_text().split())
        ids = [i for i in ids if i in keep]
    if args.limit:
        ids = ids[:args.limit]
    i, n = map(int, args.shard.split('/'))
    if not 0 <= i < n:
        raise ValueError('shard must be zero-based i/n')
    return ids[i * len(ids) // n:(i + 1) * len(ids) // n]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--split', choices=('train', 'dev', 'test'), default=None, help='restrict ids (alignment run)')
    ap.add_argument('--limit', type=int, default=0, help='first N ids (smoke)')
    ap.add_argument('--ids-file', default=None, help='whitespace-separated id subset (tests)')
    ap.add_argument('--out-root', type=Path, default=OUT_ROOT)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--fake', action='store_true', help='CPU unit test with tests/fake_venc.py')
    ap.add_argument('--check-only', action='store_true')
    args = ap.parse_args(argv)
    if args.ckpt != Path(args.ckpt).name:
        raise ValueError('bad ckpt id')

    import numpy as np
    import torch
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    torch.set_num_interop_threads(1)
    ids = select_ids(args)
    out = args.out_root / args.ckpt
    status = out / '_status'
    tag = f"{args.split or 'all'}_{args.limit or 'full'}{'_ids' if args.ids_file else ''}_{args.shard.replace('/', 'of')}"

    if args.fake:
        sys.path.insert(0, str(HERE / 'tests'))
        from fake_venc import load_encoder
    else:
        sys.path.insert(0, str(VE_CODE))
        from venc import load_encoder

    spec_cache = status / 'spec.json'
    enc = None
    if spec_cache.exists():
        spec = json.loads(spec_cache.read_text())
    else:
        if args.check_only:
            emit('CHECK', passed=False, reason='no spec.json yet (never extracted)'); return 1
        t0 = time.perf_counter()
        enc = load_encoder(args.ckpt, device=args.device, dtype=torch.bfloat16)
        spec = jsonable(dict(enc.spec))
        emit('MODEL_READY', load_seconds=time.perf_counter() - t0)
    proto, digest = protocol(spec)
    L, D = proto['layer_count'], proto['dim']
    pending = [i for i in ids if not complete(out / f'{i}.npz', digest, L, D)]
    emit('START', ckpt=args.ckpt, shard=args.shard, split=args.split, limit=args.limit, selected=len(ids),
         pending=len(pending), protocol_hash=digest, out=str(out))
    if args.check_only:
        emit('CHECK', passed=not pending, n_missing=len(pending), first_missing=pending[:10])
        return int(bool(pending))
    status.mkdir(parents=True, exist_ok=True)
    if not pending:
        (status / f'{tag}.DONE').write_text(json.dumps(dict(n=len(ids), protocol_hash=digest)) + '\n')
        emit('COMPLETE', skipped=len(ids), model_loaded=enc is not None)
        return 0

    lock = (status / f'{tag}.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    pidfile = status / f'{tag}.pid'
    pidfile.write_text(f'{os.getpid()}\n')
    (status / f'{tag}.FAILED').unlink(missing_ok=True)
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    ok = False
    try:
        if enc is None:
            t0 = time.perf_counter()
            enc = load_encoder(args.ckpt, device=args.device, dtype=torch.bfloat16)
            emit('MODEL_READY', load_seconds=time.perf_counter() - t0)
            if protocol(jsonable(dict(enc.spec)))[1] != digest:
                raise RuntimeError('encoder spec changed since spec.json was cached; delete _status/spec.json '
                                   'only after deciding whether existing features are stale')
        if not spec_cache.exists():
            spec_cache.write_text(json.dumps(spec, indent=1, sort_keys=True) + '\n')
        pool_dev = torch.device(args.device if torch.cuda.is_available() and not args.fake else 'cpu')
        names = proto['layers']
        splits_sha = hashlib.sha256(SPLITS.read_bytes()).hexdigest()
        code_sha = dict(extract=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        venc_tree=None if args.fake else sha_tree(VE_CODE / 'venc'))
        T_ref = None
        streaming = 'on_layer' in inspect.signature(enc.forward_layers).parameters
        emit('ENCODER', streaming=streaming, load_info=getattr(enc, 'spec', {}).get('load_info'))
        for n_done, ident in enumerate(pending):
            if STOP:
                break
            t0 = time.perf_counter()
            raw = np.load(FRAMES_DIR / f'{ident}.npy', allow_pickle=False)
            assert raw.shape == (N_FRAMES, RES, RES, 3) and raw.dtype == np.uint8, (ident, raw.shape, raw.dtype)
            if torch.cuda.is_available() and pool_dev.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(pool_dev)
            tc = time.perf_counter()
            g_all, q_all, grid_hw = [None] * L, [None] * L, [None]

            def on_layer(i, z):
                z = z if isinstance(z, torch.Tensor) else torch.from_numpy(np.asarray(z))
                if z.shape[-1] != D:
                    raise RuntimeError(f'layer dim {z.shape[-1]} != spec dim {D}')
                if g_all[i] is not None:
                    raise RuntimeError(f'layer {i} captured twice')
                grid_hw[0] = list(z.shape[:3])
                g, q = pool_layer(z.to(pool_dev), torch)
                g_all[i], q_all[i] = g.to('cpu', torch.float16), q.to('cpu', torch.float16)

            with torch.inference_mode():
                if streaming:
                    enc.forward_layers(raw, layers=None, on_layer=on_layer)
                else:
                    outs = enc.forward_layers(raw, layers=None)
                    if len(outs) != L:
                        raise RuntimeError(f'forward_layers returned {len(outs)} layers, spec says {L}')
                    for i, z in enumerate(outs):
                        on_layer(i, z)
                    del outs
            if any(g is None for g in g_all):
                raise RuntimeError('missing layers: ' + str([i for i, g in enumerate(g_all) if g is None]))
            grid_hw = grid_hw[0]
            if pool_dev.type == 'cuda':
                torch.cuda.synchronize(pool_dev)
            compute = time.perf_counter() - tc
            arrays = {'feat_global': torch.stack(g_all)[:, None].numpy(),
                      'feat_grid4': torch.stack(q_all)[:, None].numpy()}
            validate_arrays(arrays, L, D, T_ref)
            T_ref = arrays['feat_global'].shape[2]
            meas = dict(compute_seconds=compute, total_before_write=time.perf_counter() - t0,
                        token_grid=grid_hw,
                        peak_allocated_GiB=(torch.cuda.max_memory_allocated(pool_dev) / 2**30
                                            if pool_dev.type == 'cuda' else None),
                        shapes={k: list(v.shape) for k, v in arrays.items()})
            meta = dict(protocol=proto, protocol_hash=digest, row=args.ckpt, ckpt_id=args.ckpt, id=ident,
                        input_frames=N_FRAMES, layer_count=L, layers=names, sigmas=[],
                        splits_sha256=splits_sha, cache_rgb_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),
                        code_sha256=code_sha, encoder_spec_full=jsonable(dict(enc.spec)), measurement=meas)
            atomic_save(out / f'{ident}.npz', arrays, meta)
            if n_done < 3 or n_done % 100 == 0:
                emit('CLIP', id=ident, n=n_done + 1, of=len(pending), total_seconds=time.perf_counter() - t0, **meas)
        if STOP:
            emit('STOPPED'); return 143
        (status / f'{tag}.DONE').write_text(json.dumps(dict(n=len(ids), protocol_hash=digest)) + '\n')
        emit('COMPLETE', extracted=len(pending))
        ok = True
        return 0
    finally:
        if not ok and not STOP:
            (status / f'{tag}.FAILED').write_text(time.strftime('%F %T') + '\n')
        if pidfile.exists() and pidfile.read_text().strip() == str(os.getpid()):
            pidfile.unlink()
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


if __name__ == '__main__':
    raise SystemExit(main())
