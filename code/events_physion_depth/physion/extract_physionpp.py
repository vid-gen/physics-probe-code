#!/usr/bin/env python3
"""Physion++ feature extraction through the shared venc adapter layer (see code/events_physion_depth/physion/README.md).

Input  : $DATA_ROOT/physionpp/frames32/<split>/<uid>.npy  uint8 (32,384,384,3)  (truncated before
         start_frame_for_prediction, rint(linspace(0, sfp-1, 32)), INTER_AREA 256->384)
         $DATA_ROOT/physionpp/masks32/<split>/<uid>.npz    target-object mask (32,256,256) at the same frames
Output : $OUTPUT_ROOT/features_venc/physionpp/<ckpt>/<split>/<uid>.npz
         feat_global (L,T',D) fp16  spatial mean of every token grid slice
         feat_mask   (L,T',D) fp16  target-mask weighted spatial mean (weights = target-pixel fraction of each token,
                                    averaged over the tubelet frames); slices with zero mask weight are 0
         mask_w      (T',)    fp32  per-slice total mask weight (0 => no target visible in that slice)
         meta_json
Labels never enter the encoder. Idempotent: complete files (protocol hash + shapes + finite) are skipped.
Writes <out>/EXTRACT_DONE.json when every selected trial is complete (full run only).

Usage: python extract_physionpp.py --ckpt vjepa21_vitG [--splits readout,test] [--smoke 5] [--uids a,b] [--fake]
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import signal
import sys
import threading
import queue as _q
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
VE_CODE = HERE.parent
DATA = Path(os.environ.get('DATA_ROOT', '.')) / 'physionpp'
FEAT = Path(os.environ.get('OUTPUT_ROOT', '.')) / 'features_venc' / 'physionpp'
NT, RES = 32, 384
POOL_VERSION = 'physionpp-pool-v1: fp32 spatial mean + target-mask weighted mean (token fraction, tubelet-avg)'
STOP = False


def _stop(signum, _frame):
    global STOP
    STOP = True


def emit(event, **kw):
    print(json.dumps(dict(event=event, t=round(time.time(), 1), **kw), sort_keys=True, default=str), flush=True)


def load_mask(path):
    import numpy as np
    z = np.load(path)
    shp = tuple(int(s) for s in z['shape'])
    return np.unpackbits(z['packed'], axis=1)[:, :shp[1] * shp[2]].reshape(shp).astype(bool)


def protocol(spec, geo):
    proto = dict(version='physionpp-v1', ckpt=spec['ckpt_id'], frames=NT, cache_res=RES,
                 sampling='rint(linspace(0, sfp-1, 32)); observation truncated before start_frame_for_prediction',
                 resize='cv2 INTER_AREA 256->384 square, no crop', encoder_input=geo, n_layers=spec['n_layers'],
                 dim=spec['dim'], tubelet=spec['tubelet'], patch=spec['patch'], dtype=spec.get('dtype'),
                 pooling=POOL_VERSION, mask_source='NNNN_id.json COCO-RLE, idx=object index (Obi: n_obj+k)')
    return proto, hashlib.sha256(json.dumps(proto, sort_keys=True).encode()).hexdigest()


def mask_token_weights(mask_bool, geo, t_out, tubelet, device):
    """(T,256,256) bool -> (T',gh,gw) float32 target fraction per token, matching venc.prepare geometry."""
    import torch
    import torch.nn.functional as F
    m = torch.from_numpy(mask_bool.astype('float32')).to(device)[:, None]
    c = geo['content']
    m = F.interpolate(m, size=(c, c), mode='bilinear', align_corners=False, antialias=True).clamp_(0, 1)
    a, b = geo['pad']
    if a or b:
        m = F.pad(m, (a, b, a, b), value=0.0)
    gh, gw = geo['grid']
    w = F.adaptive_avg_pool2d(m, (gh, gw))[:, 0]
    T = w.shape[0]
    if t_out * tubelet != T:
        raise RuntimeError(f'cannot map {T} frames onto {t_out} slices with tubelet {tubelet}')
    return w.reshape(t_out, tubelet, gh, gw).mean(1)


def pool_layer(z, w):
    """z (T',h,w,D) any dtype on device; w (T',h,w) fp32 -> (global (T',D), masked (T',D)) fp32."""
    zf = z.float()
    g = zf.mean(dim=(1, 2))
    ws = w.sum(dim=(1, 2))
    m = (zf * w[..., None]).sum(dim=(1, 2)) / ws.clamp_min(1e-12)[:, None]
    m = m * (ws > 0).float()[:, None]
    return g, m


def validate(arrs, L, T, D):
    import numpy as np
    for k in ('feat_global', 'feat_mask'):
        a = arrs[k]
        if a.shape != (L, T, D) or a.dtype != np.float16 or not np.isfinite(a).all():
            raise ValueError(f'{k}: {a.shape} {a.dtype}')
    if arrs['mask_w'].shape != (T,):
        raise ValueError('mask_w shape')


def complete(path, digest, L, T, D):
    import numpy as np
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as z:
            if json.loads(str(z['meta_json']))['protocol_hash'] != digest:
                return False
            validate({k: z[k] for k in ('feat_global', 'feat_mask', 'mask_w')}, L, T, D)
        return True
    except Exception:
        return False


def atomic_save(path, arrays, meta):
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    try:
        with tmp.open('wb') as f:
            np.savez(f, **arrays, meta_json=np.array(json.dumps(meta, sort_keys=True, default=str)))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def select(args):
    """Trial list from meta/trials_index.json (pandas-free, so it also runs in the videoprism_jax env)."""
    recs = json.loads((Path(args.data) / 'meta' / 'trials_index.json').read_text())
    splits = set(args.splits.split(','))
    recs = [r for r in recs if r['split'] in splits]
    if args.uids:
        want = set(args.uids.split(','))
        recs = [r for r in recs if r['uid'] in want]
    elif args.smoke:
        seen, pick = set(), []
        for r in sorted(recs, key=lambda r: (r['scenario'], r['y_ocp'], r['uid'])):
            if r['scenario'] not in seen:
                seen.add(r['scenario']); pick.append(r)
        recs = pick[:args.smoke]
    return [(r['split'], r['uid']) for r in recs]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--splits', default='readout,test')
    ap.add_argument('--smoke', type=int, default=0, help='≤N trials (one per scenario), output to _smoke/')
    ap.add_argument('--uids', default='')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--data', default=str(DATA))
    ap.add_argument('--out', default='')
    ap.add_argument('--fake', action='store_true', help='CPU fake encoder (tests only)')
    ap.add_argument('--force', action='store_true', help='re-validate even if EXTRACT_DONE.json exists')
    args = ap.parse_args(argv)
    import numpy as np
    import torch
    torch.set_num_threads(4)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if args.fake:
        sys.path.insert(0, str(HERE / 'tests'))
        from fake_venc import load_encoder
    else:
        sys.path.insert(0, str(VE_CODE))
        from venc import load_encoder
    full = not (args.smoke or args.uids)
    out = Path(args.out) if args.out else FEAT / ('_smoke' if not full else '') / args.ckpt
    items = select(args)
    out.mkdir(parents=True, exist_ok=True)
    if full and (out / 'EXTRACT_DONE.json').exists() and not args.force:
        emit('ALREADY_DONE', out=str(out))
        return 0
    lock = (out / '.extract.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (out / 'extract.pid').write_text(f'{os.getpid()}\n')
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    t0 = time.time()
    enc = load_encoder(args.ckpt, device=args.device, dtype=torch.bfloat16)
    spec = enc.spec
    geo = enc.geometry(RES)
    L, D = spec['n_layers'], spec['dim']
    T = enc.t_out(NT)
    proto, digest = protocol(spec, geo)
    pending = [(s, u) for s, u in items if not complete(out / s / f'{u}.npz', digest, L, T, D)]
    emit('START', ckpt=args.ckpt, selected=len(items), pending=len(pending), load_s=round(time.time() - t0, 1),
         T_out=T, grid=geo['grid'], protocol_hash=digest, out=str(out))
    (out / 'protocol.json').write_text(json.dumps(dict(protocol=proto, protocol_hash=digest, spec=spec), indent=1, default=str))

    qq: _q.Queue = _q.Queue(maxsize=4)

    def loader():
        for s, u in pending:
            if STOP:
                break
            fr = np.load(Path(args.data) / 'frames32' / s / f'{u}.npy', allow_pickle=False)
            mk = load_mask(Path(args.data) / 'masks32' / s / f'{u}.npz')
            qq.put((s, u, fr, mk))
        qq.put(None)

    th = threading.Thread(target=loader, daemon=True)
    th.start()
    n_done = 0
    times = []
    while True:
        item = qq.get()
        if item is None or STOP:
            break
        s, u, fr, mk = item
        assert fr.shape == (NT, RES, RES, 3) and fr.dtype == np.uint8, (u, fr.shape)
        assert mk.shape == (NT, 256, 256), (u, mk.shape)
        ts = time.time()
        w = mask_token_weights(mk, geo, T, spec['tubelet'] if T != NT else 1, enc.device)
        G = torch.empty((L, T, D), dtype=torch.float32, device=enc.device)
        M = torch.empty_like(G)
        seen = set()

        def on_layer(i, z):
            g, m = pool_layer(z, w)
            G[i], M[i] = g, m
            seen.add(i)

        enc.forward_layers(fr, layers=None, input_res=RES, on_layer=on_layer)
        if len(seen) != L:
            raise RuntimeError(f'captured {len(seen)} of {L} layers')
        arrays = dict(feat_global=G.half().cpu().numpy(), feat_mask=M.half().cpu().numpy(),
                      mask_w=w.sum(dim=(1, 2)).float().cpu().numpy())
        validate(arrays, L, T, D)
        meta = dict(protocol_hash=digest, ckpt=args.ckpt, uid=u, split=s,
                    frames_sha256=hashlib.sha256(fr.tobytes()).hexdigest(),
                    peak_alloc_GiB=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() else None)
        atomic_save(out / s / f'{u}.npz', arrays, meta)
        n_done += 1
        times.append(time.time() - ts)
        if n_done <= 3 or n_done % 50 == 0:
            emit('TRIAL', n=n_done, of=len(pending), uid=u, sec=round(times[-1], 2), mask_slices=int((arrays['mask_w'] > 0).sum()),
                 peak_GiB=meta['peak_alloc_GiB'])
    ok = all(complete(out / s / f'{u}.npz', digest, L, T, D) for s, u in items) if not STOP else False
    emit('END', done=n_done, stopped=STOP, all_complete=ok, mean_sec=round(float(np.mean(times)), 3) if times else None,
         wall_s=round(time.time() - t0, 1))
    if ok and full:
        (out / 'EXTRACT_DONE.json').write_text(json.dumps(dict(n=len(items), protocol_hash=digest, finished=time.ctime()), indent=1))
    (out / 'extract.pid').unlink(missing_ok=True)
    fcntl.flock(lock, fcntl.LOCK_UN)
    lock.close()
    if hasattr(enc, 'close'):
        enc.close()
    return 0 if ok else (143 if STOP else 1)


if __name__ == '__main__':
    raise SystemExit(main())
