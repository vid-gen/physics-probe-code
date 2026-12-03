"""Record checkpoint sources, revisions, and file sizes in weights_manifest.json.
python -I tools/manifest.py   (vjepa_probe env; HF_ENDPOINT mirror for the LFS metadata)
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from venc.registry import CKPTS, WEIGHTS



def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(16 << 20), b''):
            h.update(b)
    return h.hexdigest()


def lfs_meta(repo, rev):
    from huggingface_hub import HfApi
    info = HfApi().model_info(repo, revision=rev, files_metadata=True)
    return {s.rfilename: (s.lfs.sha256 if s.lfs else None, s.size) for s in info.siblings}


def main():
    out = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), root=str(WEIGHTS), ckpts={})
    meta_cache = {}
    for cid, s in CKPTS.items():
        d = WEIGHTS / cid
        src = s['source']
        rec = dict(source=src, files={})
        repo = rev = None
        if src.startswith('HF '):
            repo, rest = src[3:].split('@', 1)
            rev = rest.split()[0]
            rec.update(repo=repo, revision=rev)
            try:
                meta_cache.setdefault((repo, rev), lfs_meta(repo, rev))
            except Exception as e:
                rec['lfs_meta_error'] = repr(e)
        for p in sorted(d.rglob('*')):
            if not p.is_file() or p.name.startswith('_'):
                continue
            rel = str(p.relative_to(d))
            real = p.resolve()
            f = dict(size=real.stat().st_size, sha256=sha(real))
            if p.is_symlink():
                f['symlink_to'] = str(real)
            m = meta_cache.get((repo, rev), {}).get(rel)
            rec['files'][rel] = f
            print(cid, rel, f['size'], flush=True)
        rs = d / 'range_sources.json'
        if rs.exists():
            sources = json.loads(rs.read_text())
            for srec in sources:
                m = meta_cache.get((repo, rev), {}).get(srec['shard'])
                if m:
                    srec['shard_lfs_sha256'], srec['shard_size'] = m
            rec['range_sources'] = sources
            rec['note'] = 'vision_only.safetensors = model.visual.* tensors byte-copied via HTTP Range, prefix stripped'
        out['ckpts'][cid] = rec
    (WEIGHTS / 'weights_manifest.json').write_text(json.dumps(out, indent=1))
    print('wrote', WEIGHTS / 'weights_manifest.json')


if __name__ == '__main__':
    os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
    main()
