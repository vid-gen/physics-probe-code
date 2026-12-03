"""Download one checkpoint into ROOT/cache/venc_weights/<ckpt_id>/ (plan §1).

Usage: python -I dl_weights.py <ckpt_id>
Writes <dest>/_DONE (json with file list) on success; never touches other dirs.
Qwen3-VL rows: HTTP Range fetch of model.visual.* tensors only -> vision_only.safetensors
(keys stripped of the 'model.visual.' prefix, loadable strict into Qwen3VLVisionModel).
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get('DATA_ROOT', '.'))
DEST = ROOT / 'cache' / 'venc_weights'
MIRROR = os.environ.get('HF_ENDPOINT', 'https://hf-mirror.com')

HF = {
    'vjepa2_vitl_256': ('facebook/vjepa2-vitl-fpc64-256', 'b3c1679b7c34d3255ef3547f27c7b226aefab26f',
                        ['config.json', 'model.safetensors', 'video_preprocessor_config.json']),
    'vjepa2_vith_256': ('facebook/vjepa2-vith-fpc64-256', 'b5eac8703e3efdc1547fbb6ddfbeb133dc0bdee5',
                        ['config.json', 'model.safetensors', 'video_preprocessor_config.json']),
    'vjepa2_vitg_256': ('facebook/vjepa2-vitg-fpc64-256', '875c192b7b704b87d1e1d99345769632dd5f739a',
                        ['config.json', 'model.safetensors', 'video_preprocessor_config.json']),
    'vjepa2_vitg_384': ('facebook/vjepa2-vitg-fpc64-384', '12ca91694b230e0d4b5b0078af6f4ae1d51e933d',
                        ['config.json', 'model.safetensors', 'video_preprocessor_config.json']),
    'videomaev2_b': ('OpenGVLab/VideoMAE2', '706cc172d65ebd4dedbee3f9c0183a93df9fa125',
                     ['distill/vit_b_k710_dl_from_giant.pth']),
    'videomaev2_g': ('OpenGVLab/VideoMAE2', '706cc172d65ebd4dedbee3f9c0183a93df9fa125',
                     ['mae-g/vit_g_hybrid_pt_1200e_k710_ft.pth']),
    'videoprism_b': ('google/videoprism-base-f16r288', 'be719a406d563b66f0ac969e7c94bab8e997c81a',
                     ['flax_base_f16r288_repeated.npz', 'README.md']),
    'videoprism_l': ('google/videoprism-large-f8r288', '8e5ab1916e7930896d38f67f4afb92642b316986',
                     ['flax_large_f8r288_repeated.npz', 'README.md']),
}
FBAI = {
    'vjepa21_vitb': 'https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt',
    'vjepa21_vitl': 'https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt',
    'vjepa21_vitg': 'https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitg_384.pt',
}
QWEN = {
    'qwen3vl_2b_vis': ('Qwen/Qwen3-VL-2B-Instruct', '89644892e4d85e24eaac8bacfd4f463576704203'),
    'qwen3vl_4b_vis': ('Qwen/Qwen3-VL-4B-Instruct', 'ebb281ec70b05090aa6165b016eac8ec08e71b17'),
    'qwen3vl_8b_vis': ('Qwen/Qwen3-VL-8B-Instruct', '0c351dd01ed87e9c1b53cbc748cba10e6187ff3b'),
}
QWEN_SMALL = ['config.json', 'preprocessor_config.json', 'video_preprocessor_config.json']


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def curl(url: str, out: Path, extra=()):
    """Resumable download with retries."""
    out.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(8):
        r = subprocess.run(['curl', '-L', '--fail', '-sS', '-C', '-', '--retry', '5', '--retry-delay', '5',
                            '--connect-timeout', '30', '-o', str(out), *extra, url])
        if r.returncode == 0:
            return
        log(f'curl rc={r.returncode} attempt {attempt}, retry')
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f'curl failed: {url}')


def hf_url(repo, rev, f):
    return f'{MIRROR}/{repo}/resolve/{rev}/{f}'


def range_get(url: str, start: int, end_incl: int) -> bytes:
    """HTTP Range via curl -L (python3.10 urllib does not follow 308 redirects of hf-mirror)."""
    for attempt in range(8):
        r = subprocess.run(['curl', '-L', '--fail', '-sS', '--connect-timeout', '30', '--max-time', '900',
                            '-r', f'{start}-{end_incl}', url], capture_output=True)
        data = r.stdout
        if r.returncode == 0 and len(data) == end_incl - start + 1:
            return data
        log(f'range retry {attempt}: rc={r.returncode} len={len(data)} {r.stderr[:200]!r}')
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f'range failed {url} {start}-{end_incl}')


def qwen(ckpt, repo, rev, d: Path):
    for f in QWEN_SMALL + ['model.safetensors.index.json']:
        if (d / f).exists():
            (d / f).unlink()
    for f in QWEN_SMALL:
        curl(hf_url(repo, rev, f), d / f)
    idx_path = d / 'model.safetensors.index.json'
    try:
        curl(hf_url(repo, rev, 'model.safetensors.index.json'), idx_path)
        wmap = json.loads(idx_path.read_text())['weight_map']
        shards = sorted(set(wmap.values()))
    except RuntimeError:
        if idx_path.exists():
            idx_path.unlink()
        shards = ['model.safetensors']
    tensors = {}
    sources = []
    for sh in shards:
        url = hf_url(repo, rev, sh)
        n = struct.unpack('<Q', range_get(url, 0, 7))[0]
        header = json.loads(range_get(url, 8, 8 + n - 1))
        base = 8 + n
        vis = sorted((k, v) for k, v in header.items() if k.startswith('model.visual.'))
        log(f'{sh}: header {n} B, {len(vis)} visual tensors')
        if not vis:
            continue
        lo = min(v['data_offsets'][0] for _, v in vis)
        hi = max(v['data_offsets'][1] for _, v in vis)
        buf = bytearray()
        step = 256 << 20
        for s in range(lo, hi, step):
            e = min(hi, s + step)
            buf += range_get(url, base + s, base + e - 1)
            log(f'{sh}: {len(buf) / 1e9:.2f}/{(hi - lo) / 1e9:.2f} GB')
        for k, v in vis:
            a, b = v['data_offsets']
            tensors[k[len('model.visual.'):]] = (v['dtype'], v['shape'], bytes(buf[a - lo:b - lo]))
        sources.append(dict(shard=sh, span=[base + lo, base + hi], n_tensors=len(vis)))
        del buf
    hdr, off = {}, 0
    for k in sorted(tensors):
        dt, shp, raw = tensors[k]
        hdr[k] = dict(dtype=dt, shape=shp, data_offsets=[off, off + len(raw)])
        off += len(raw)
    hdr['__metadata__'] = dict(format='pt', source=f'{repo}@{rev}', note='model.visual.* via HTTP Range, prefix stripped')
    hb = json.dumps(hdr, separators=(',', ':')).encode()
    hb += b' ' * ((8 - len(hb) % 8) % 8)
    tmp = d / 'vision_only.safetensors.partial'
    with tmp.open('wb') as f:
        f.write(struct.pack('<Q', len(hb)))
        f.write(hb)
        for k in sorted(tensors):
            f.write(tensors[k][2])
    tmp.replace(d / 'vision_only.safetensors')
    (d / 'range_sources.json').write_text(json.dumps(sources, indent=1))
    log(f'wrote vision_only.safetensors: {len(tensors)} tensors, {off / 1e9:.3f} GB')


def main():
    ckpt = sys.argv[1]
    d = DEST / ckpt
    d.mkdir(parents=True, exist_ok=True)
    for m in ('_DONE', '_FAILED'):
        if (d / m).exists() and m == '_FAILED':
            (d / m).unlink()
    if (d / '_DONE').exists():
        log('already done')
        return
    t0 = time.time()
    try:
        if ckpt in HF:
            repo, rev, files = HF[ckpt]
            for f in files:
                curl(hf_url(repo, rev, f), d / f)
                log('got', f)
        elif ckpt in FBAI:
            url = FBAI[ckpt]
            curl(url, d / url.rsplit('/', 1)[1])
        elif ckpt in QWEN:
            qwen(ckpt, *QWEN[ckpt], d)
        else:
            raise KeyError(ckpt)
        (d / '_DONE').write_text(json.dumps(dict(ckpt=ckpt, seconds=round(time.time() - t0, 1))))
        log('DONE', ckpt)
    except Exception as e:
        (d / '_FAILED').write_text(repr(e))
        raise


if __name__ == '__main__':
    main()
