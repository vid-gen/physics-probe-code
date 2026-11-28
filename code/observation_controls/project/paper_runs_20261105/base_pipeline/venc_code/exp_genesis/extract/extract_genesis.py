#!/usr/bin/env python3
"""Genesis per-layer pooled features through the shared venc adapter (E-G1).

One entry for the three datasets; the model is loaded once per process and the merged list is walked
(main 1332 x 5 modes, camera 2664 x 2, shape 320 x 1):
  python extract_genesis.py --ckpt <ckpt_id> [--dataset all|main|camera|shape|a,b] [--shard k/n] [--modes a,b]
                            [--limit N] [--ids id1,id2] [--out-root DIR] [--isolation-check] [--mem-peak-gb G]

Protocol = PKG/03_code_and_protocol/physics_allmodels_32x384_20260923/genesis_core/extract.py (encode/main), applied to every
venc checkpoint:
  * visible prefix only (rgb[:prefix_frames]); 32 slots = rint(linspace(0,prefix-1,32)) (= encoder_source_indices);
    static/terminal = first/last visible frame repeated 32x (old code feeds rgb[j:j+1] -> linspace(0,0,32));
    shuffle/reverse = temporal_capacity/b_common.py block permutation / reversal (main only by default).
  * frames are native 384 (resize is the identity, checked); the venc adapter applies the model's own normalisation,
    resize (patch 14: 392) or zero padding (VideoPrism: 396), bf16 weights + bf16 autocast.
  * target mask: area-resized like the frames (identity at 384), resized (area) / zero-padded exactly like the frames
    for 392/396 encoders, then per-token coverage = avg_pool3d over (tubelet, patch, patch); not binarised.
  * after EVERY layer: target = sum(w z)/sum(w); global = mean of all tokens; delta = late-half minus early-half
    w-weighted means (T'/2 split), all fp32 (= extract.py:51-62, mass_probe.genesis.pool.pool_tokens).
Output ROOT/features_venc/genesis/<dataset>/<ckpt_id>/<file_id>.npz (float32):
  {mode}_{target|global|delta} (L,D), {mode}_source_indices (32,), sample_id, video_sha, prefix_frames,
  protocol_sha, layer_names, dataset, ckpt_id.
Idempotent: complete files (same protocol_sha, all keys) are skipped; atomic writes; SIGTERM finishes the sample.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
VE_CODE = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(VE_CODE))
import numpy as np

import gdata as G

ROOT = G.ROOT
OUT_ROOT = Path(os.path.join(os.environ.get('DATA_ROOT', '.'), 'paper_runs_20261105/features/genesis'))
POOLS = ('target', 'global', 'delta')
VOLATILE_SPEC_KEYS = ('load_info', 'load_seconds')
PROTOCOL_VERSION = 'genesis-venc-v1'
STOP = {'flag': False}


def _stop(signum, _frame):
    STOP['flag'] = True
    print(f'[stop] signal {signum}: finishing current sample', flush=True)


def emit(event, **kw):
    print(json.dumps(dict(event=event, time=time.strftime('%H:%M:%S'), **kw), ensure_ascii=False, default=str),
          flush=True)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return str(x)


def dump_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.tmp.{os.getpid()}')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True), encoding='utf-8')
    os.replace(tmp, path)



def mask_tokens(mask_u8: np.ndarray, geo: dict, grid, tubelet: int, device):
    """(T,384,384) uint8 coverage -> token weights (T',h,w) fp32 on device (old extract.py:41,51 generalised)."""
    import torch
    import torch.nn.functional as F
    m = torch.from_numpy(np.ascontiguousarray(mask_u8)).float()[:, None]
    m = F.interpolate(m, size=(G.SIZE, G.SIZE), mode='area')
    c = geo['content']
    if c != G.SIZE:
        m = F.interpolate(m, size=(c, c), mode='area')
    a, b = geo['pad']
    if a or b:
        m = F.pad(m, (a, b, a, b), value=0.0)
    m = m[:, 0].to(device)
    e = geo['encoded']
    gh, gw = grid
    assert m.shape[1:] == (e, e) and e % gh == 0 and e % gw == 0, (tuple(m.shape), e, grid)
    t = m.shape[0]
    assert t % tubelet == 0
    return F.avg_pool3d(m[None, None], (tubelet, e // gh, e // gw), (tubelet, e // gh, e // gw))[0, 0]


class MatmulPooler:
    """Default pooler: the three pools as ONE fp32 GEMM per layer (rows = target weights / sum(w), 1/N,
    early-half weights / sum, late-half weights / sum; delta = late - early). Same definition as
    mass_probe.genesis.pool.pool_tokens; only the fp32 summation order differs (TF32 off; max rel. diff vs
    pool_tokens ~1e-6, tests/test_pool.py). Used because the GPUs are shared and time-sliced: ~15 small kernels per
    layer cost ~30 ms/layer, one GEMM ~3 ms."""

    def __init__(self, w, n_layers):
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        w = w.float()
        T = w.shape[0]
        tw = w.reshape(T, -1)
        h = T // 2
        e, l = torch.zeros_like(tw), torch.zeros_like(tw)
        e[:h], l[h:] = tw[:h], tw[h:]
        sw, se, sl = tw.sum(), e.sum(), l.sum()
        assert float(sw) > 0, 'sum(w)=0'
        assert float(se) > 0 and float(sl) > 0, 'delta: empty half'
        n = tw.numel()
        self.W = torch.stack([tw.reshape(-1) / sw, torch.full((n,), 1.0 / n, device=tw.device),
                              e.reshape(-1) / se, l.reshape(-1) / sl])
        self.out = [None] * n_layers

    def add(self, i, z):
        import torch
        D = z.shape[-1]
        with torch.autocast(device_type=z.device.type, enabled=False):
            r = self.W @ z.reshape(-1, D).float()
        assert r.dtype == torch.float32
        self.out[i] = r

    def result(self, layers):
        import torch
        vals = [self.out[i] for i in layers]
        assert all(v is not None for v in vals), 'missing layers'
        a = torch.stack(vals).cpu().numpy()
        res = dict(target=np.ascontiguousarray(a[:, 0]), delta=np.ascontiguousarray(a[:, 3] - a[:, 2]))
        res['global'] = np.ascontiguousarray(a[:, 1])
        for p, v in res.items():
            assert np.isfinite(v).all(), f'non-finite {p}'
        return res


class GPUPooler:
    """Same arithmetic as mass_probe.genesis.pool.pool_tokens (checked bitwise in tests), results kept on GPU.
    Exact but slow on time-sliced GPUs; select with GENESIS_POOLER=exact."""

    def __init__(self, w, n_layers):
        self.w = w.float()
        T = self.w.shape[0]
        self.tw = self.w.reshape(T, -1)
        h = T // 2
        self.early, self.late = list(range(h)), list(range(h, T))
        self.flat_w = self.tw.reshape(-1)
        assert float(self.tw.sum()) > 0, 'sum(w)=0'
        assert float(self.tw[self.early].sum()) > 0 and float(self.tw[self.late].sum()) > 0, 'delta: empty half'
        self.out = {p: [None] * n_layers for p in POOLS}

    def add(self, i, z):
        T = self.tw.shape[0]
        D = z.shape[-1]
        zt = z.float().reshape(T, -1, D)
        flat_z = zt.reshape(-1, D)
        target = (flat_z * self.flat_w[:, None]).sum(0) / self.flat_w.sum()
        glob = flat_z.mean(0)
        e_w, l_w = self.tw[self.early], self.tw[self.late]
        early = (zt[self.early] * e_w[:, :, None]).sum((0, 1)) / e_w.sum()
        late = (zt[self.late] * l_w[:, :, None]).sum((0, 1)) / l_w.sum()
        self.out['target'][i] = target
        self.out['global'][i] = glob
        self.out['delta'][i] = late - early

    def result(self, layers):
        import torch
        res = {}
        for p in POOLS:
            vals = [self.out[p][i] for i in layers]
            assert all(v is not None for v in vals), f'missing layers for {p}'
            a = torch.stack(vals).float().cpu().numpy()
            assert np.isfinite(a).all(), f'non-finite {p}'
            res[p] = a
        return res


POOLER = GPUPooler if os.environ.get('GENESIS_POOLER', 'matmul') == 'exact' else MatmulPooler
POOLER_NAME = 'exact' if POOLER is GPUPooler else 'matmul_fp32'


def encode(enc, rgb, mask, idx, layers):
    """One forward on 32 frames rgb[idx]; returns {pool: (L,D) float32}."""
    geo = enc.geometry(G.SIZE)
    grid = tuple(geo['grid'])
    tub = enc.static['tubelet']
    idx = np.asarray(idx, dtype='int64')
    frames = np.ascontiguousarray(rgb[idx])
    assert frames.shape == (G.FRAMES, G.SIZE, G.SIZE, 3) and frames.dtype == np.uint8
    w = mask_tokens(mask[idx], geo, grid, tub, enc.device)
    pooler = POOLER(w, enc.static['n_layers'])
    enc.forward_layers(frames, layers=layers, input_res=G.SIZE, on_layer=pooler.add)
    return pooler.result(layers)



def make_protocol(enc, dataset, modes):
    spec = {k: v for k, v in enc.spec.items() if k not in VOLATILE_SPEC_KEYS}
    geo = enc.geometry(G.SIZE)
    proto = dict(
        version=PROTOCOL_VERSION, executor='E-G1', dataset=dataset, ckpt_id=enc.ckpt_id, spec=jsonable(spec),
        layers=list(enc.spec['layer_names']), candidate_layers='all layers (every block output; same as old rows)',
        modes=list(modes), frames=G.FRAMES, content_size=G.SIZE, geometry=jsonable(geo),
        sampling='visible prefix only; ordered = rint(linspace(0,prefix-1,32)) = encoder_source_indices; '
                 'static/terminal = first/last visible frame x32; shuffle = 2-frame blocks permuted by '
                 'default_rng(92321).permutation(16); reverse = ordered[::-1]',
        input='uint8 RGB native 384 (resize identity) -> venc adapter (model normalisation, resize/pad, bf16)',
        mask='target_mask area->384 (identity), area->content, zero pad like RGB, avg_pool3d (tubelet,p,p); '
             'pooling only, never an input channel',
        pooling='every layer: target=sum(wz)/sum(w); global=mean all tokens (incl. pad tokens); '
                'delta=late-half minus early-half weighted means (T\'/2 split); fp32',
        reference='PKG physics_allmodels_32x384_20260923/genesis_core/extract.py; CO mass_probe.genesis.{data,pool}',
        pooler=POOLER_NAME,
        **({'videoprism_dlpack_sync': 'block_until_ready + cuda synchronize before torch reads JAX buffers'}
           if enc.static.get('family') == 'videoprism' else {}),
        dtype='float16 storage (T copy; pooled fp32 then cast; per-key fp32 fallback if |x|>6e4)')
    return jsonable(proto)


def write_protocol(out_dir: Path, proto: dict) -> str:
    p = out_dir / 'feature_protocol.json'
    if p.exists():
        old = json.loads(p.read_text(encoding='utf-8'))
        if old != proto:
            raise SystemExit(f'{p} exists with a different protocol; refusing to mix features')
    else:
        dump_json(p, proto)
    return hashlib.sha256(json.dumps(proto, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def required_keys(modes):
    return [f'{m}_{p}' for m in modes for p in POOLS] + [f'{m}_source_indices' for m in modes]


def is_complete(path: Path, row, psha, modes, n_layers) -> bool:
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as d:
            if str(d['protocol_sha']) != psha or str(d['sample_id']) != row['sample_id']:
                return False
            if str(d['video_sha']) != row['video_sha']:
                return False
            for k in required_keys(modes):
                if k not in d.files:
                    return False
            return d[f'{modes[0]}_target'].shape[0] == n_layers
    except Exception:
        return False


def save(path: Path, row, arrays, psha, layer_names, dataset, ckpt):
    out = {}
    for k, v in arrays.items():
        if k.endswith('_source_indices'):
            out[k] = v
        else:
            v = np.asarray(v, dtype=np.float32)
            out[k] = v.astype(np.float16) if np.abs(v).max() < 6.0e4 else v
    out.update(sample_id=np.array(row['sample_id']), video_sha=np.array(row['video_sha']),
               prefix_frames=np.array(int(row['prefix_frames'])), protocol_sha=np.array(psha),
               layer_names=np.array(layer_names), dataset=np.array(dataset), ckpt_id=np.array(ckpt))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.tmp.{os.getpid()}')
    try:
        with tmp.open('wb') as f:
            np.savez(f, **out)
            f.flush()
            os.fsync(f.fileno())
        with np.load(tmp, allow_pickle=False) as d:
            for k, v in out.items():
                assert np.array_equal(d[k], v), f'read-back mismatch {k}'
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def frame_key(rgb, mask, j):
    return hashlib.sha256(rgb[j].tobytes() + mask[j].tobytes()).hexdigest()


def extract_sample(enc, row, modes, layers, cache):
    rgb, mask, vsha = G.load_visible(row)
    c = len(rgb)
    arrays = {}
    for mode in modes:
        idx = G.source_indices(c, mode)
        if mode == 'ordered':
            assert idx.tolist() == row['encoder_source_indices']
        if mode in ('static', 'terminal'):
            j = 0 if mode == 'static' else c - 1
            k = frame_key(rgb, mask, j)
            if k not in cache:
                if len(cache) > 128:
                    cache.clear()
                cache[k] = encode(enc, rgb, mask, idx, layers)
            res = cache[k]
        else:
            res = encode(enc, rgb, mask, idx, layers)
        arrays.update({f'{mode}_{p}': v for p, v in res.items()})
        arrays[f'{mode}_source_indices'] = idx.astype('int64')
    return arrays, vsha


def isolation_check(enc, row, modes, layers):
    """Perturb hidden future frames (random) and confirm bitwise-identical features (old extract.py:126-136)."""
    rgb, mask, _ = G.load_visible(row)
    rgb2, mask2, _ = G.load_visible(row, future='random')
    assert np.array_equal(rgb, rgb2) and np.array_equal(mask, mask2)
    errs = {}
    for mode in modes:
        idx = G.source_indices(len(rgb), mode)
        a = encode(enc, rgb, mask, idx, layers)
        b = encode(enc, rgb2, mask2, idx, layers)
        errs[mode] = {p: float(np.abs(a[p] - b[p]).max()) for p in POOLS}
    return errs



def patch_videoprism_sync(enc):
    """venc.videoprism_jax hands JAX buffers to torch with torch.from_dlpack(a) without waiting for the async JAX
    computation: torch kernels can read the buffer before XLA has written it (observed 10-24: repeated identical
    VideoPrism-L forwards differed by up to 49 in pooled values, ~1 call in 5). In this process only, wait for the
    buffer (block_until_ready) and synchronise before torch touches it. Deterministic afterwards (logs/report.md)."""
    if enc.static.get('family') != 'videoprism' or getattr(enc, '_eg1_sync_patched', False):
        return
    import torch
    orig = enc._to_torch

    def safe(a):
        a.block_until_ready()
        t = orig(a)
        torch.cuda.synchronize()
        return t

    enc._to_torch = safe
    enc._eg1_sync_patched = True


def select(rows, args):
    if args.ids:
        keep = set(args.ids.split(','))
        rows = [r for r in rows if r['sample_id'] in keep]
    if args.tasks:
        ts = set(args.tasks.split(','))
        rows = [r for r in rows if r['task'] in ts]
    k, n = map(int, args.shard.split('/'))
    if not 0 <= k < n:
        raise ValueError('shard is zero-based k/n')
    rows = rows[k::n]
    if args.limit:
        rows = rows[:args.limit]
    return rows


def rss_gib():
    return round(int(open('/proc/self/statm').read().split()[1]) * os.sysconf('SC_PAGE_SIZE') / 2**30, 2)


def run_dataset(enc, dataset, args, modes, layers, names, emit_tag):
    import torch
    rows = select(G.samples(dataset), args)
    out_dir = args.out_root / getattr(args, 'ckpt_out', args.ckpt) / dataset
    status = out_dir / '_status'
    psha = write_protocol(out_dir, make_protocol(enc, dataset, modes))
    emit('dataset', dataset=dataset, n=len(rows), modes=modes, protocol_sha=psha[:12])
    if args.isolation_check and dataset != 'camera':
        seen, checks = set(), []
        for r in rows:
            if r['task'] in seen:
                continue
            seen.add(r['task'])
            errs = isolation_check(enc, r, modes, layers)
            ok = all(v == 0 for e in errs.values() for v in e.values())
            checks.append(dict(sample_id=r['sample_id'], task=r['task'], max_abs=errs, bitwise_equal=ok))
            emit('isolation', dataset=dataset, sample_id=r['sample_id'], bitwise_equal=ok)
            assert ok, errs
        dump_json(status / f'isolation_{emit_tag}.json', dict(status='passed', checks=checks))
    cache, n_new, n_skip, t_start, last = {}, 0, 0, time.time(), 0.0
    for i, row in enumerate(rows):
        path = out_dir / f"{row['file_id']}.npz"
        if is_complete(path, row, psha, modes, len(layers)):
            n_skip += 1
            continue
        te = time.time()
        arrays, vsha = extract_sample(enc, row, modes, layers, cache)
        save(path, row, arrays, psha, names, dataset, args.ckpt)
        n_new += 1
        now = time.time()
        if n_new <= 2 or now - last > 300:
            emit('progress', dataset=dataset, done=n_new + n_skip, total=len(rows), new=n_new, last=row['sample_id'],
                 sample_s=round(now - te, 3), mean_s=round((now - t_start) / n_new, 3),
                 torch_peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0,
                 jax_peak_gib=enc.peak_mem_gb() if hasattr(enc, 'peak_mem_gb') else None, rss_gib=rss_gib())
            last = now
        if STOP['flag']:
            break
    done = sum(is_complete(out_dir / f"{r['file_id']}.npz", r, psha, modes, len(layers)) for r in rows)
    info = dict(ckpt=args.ckpt, dataset=dataset, shard=args.shard, modes=modes, done=done, total=len(rows),
                new=n_new, skipped=n_skip, seconds=round(time.time() - t_start, 1),
                mean_s=round((time.time() - t_start) / max(n_new, 1), 3),
                torch_peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0,
                jax_peak_gib=enc.peak_mem_gb() if hasattr(enc, 'peak_mem_gb') else None, rss_gib=rss_gib(),
                protocol_sha=psha, pooler=POOLER_NAME, stopped=STOP['flag'], host=os.uname().nodename,
                cuda_visible=os.environ.get('CUDA_VISIBLE_DEVICES'), updated=time.strftime('%Y-%m-%d %H:%M:%S'))
    emit('dataset_final', **info)
    full_run = not (args.limit or args.ids or args.tasks)
    if done == len(rows):
        dump_json(status / f'DONE_{emit_tag}.json', info)
        if full_run:
            allrows = G.samples(dataset)
            if all(is_complete(out_dir / f"{r['file_id']}.npz", r, psha, modes, len(layers)) for r in allrows):
                dump_json(status / 'COMPLETE.json', dict(info, total=len(allrows), shard='all'))
        return True
    dump_json(status / f'PARTIAL_{emit_tag}.json', info)
    return False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', default='all', help='all | main | camera | shape | comma list (one model load)')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--shard', default='0/1', help='k/n, applied to each dataset list (interleaved)')
    ap.add_argument('--modes', default=None, help='override modes for every dataset; default ' +
                    json.dumps(G.DEFAULT_MODES))
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--ids', default=None, help='comma-separated sample_ids (smoke)')
    ap.add_argument('--tasks', default=None, help='comma-separated task filter (smoke)')
    ap.add_argument('--out-root', type=Path, default=OUT_ROOT)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--isolation-check', action='store_true', help='future-perturbation check on 1 sample/task')
    ap.add_argument('--random-init', action='store_true', help='P1-1: randinit_C.patch_vjepa21, out dir <ckpt>_randinit')
    ap.add_argument('--mem-peak-gb', type=float, default=0, help='cgroup guard: refuse to start if free < peak+60G')
    args = ap.parse_args(argv)
    if args.ckpt != Path(args.ckpt).name:
        raise ValueError('bad ckpt id')
    datasets = list(G.DATASETS) if args.dataset == 'all' else args.dataset.split(',')
    assert all(d in G.DATASETS for d in datasets), datasets
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    from venc import load_encoder
    from venc.guard import check_mem
    import torch
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    if args.mem_peak_gb:
        check_mem(args.mem_peak_gb)
    tag = args.shard.replace('/', 'of') + (f'_lim{args.limit}' if args.limit else '') + ('_ids' if args.ids else '') \
        + (f'_t{len(args.tasks.split(","))}' if args.tasks else '')
    t0 = time.time()
    out_ckpt = args.ckpt
    if args.random_init:
        import randinit_C
        assert args.ckpt.startswith('vjepa21'), 'random-init recipe only for V-JEPA 2.1 here'
        randinit_C.patch_vjepa21()
        out_ckpt = args.ckpt + '_randinit'
    enc = load_encoder(args.ckpt, device=args.device, dtype=torch.bfloat16)
    if args.random_init:
        enc.spec['random_init'] = randinit_C.DESCRIPTION
    args.ckpt_out = out_ckpt
    patch_videoprism_sync(enc)
    load_s = time.time() - t0
    layers = list(range(enc.spec['n_layers']))
    names = list(enc.spec['layer_names'])
    emit('loaded', ckpt=args.ckpt, datasets=datasets, shard=args.shard, load_s=round(load_s, 1), pooler=POOLER_NAME,
         geometry=enc.geometry(G.SIZE), rss_gib=rss_gib())
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    ok = True
    for ds in datasets:
        modes = args.modes.split(',') if args.modes else list(G.DEFAULT_MODES[ds])
        assert all(m in G.MODES for m in modes), modes
        ok = run_dataset(enc, ds, args, modes, layers, names, tag) and ok
        if STOP['flag']:
            ok = False
            break
    emit('final', ckpt=args.ckpt, ok=ok, seconds=round(time.time() - t0, 1), load_s=round(load_s, 1),
         torch_peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0,
         jax_peak_gib=enc.peak_mem_gb() if hasattr(enc, 'peak_mem_gb') else None, rss_gib=rss_gib())
    if not ok:
        sys.exit(3 if STOP['flag'] else 1)


if __name__ == '__main__':
    main()
