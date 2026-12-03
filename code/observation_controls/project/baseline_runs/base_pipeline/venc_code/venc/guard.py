"""cgroup memory guard (COMMON.md rule 2) + GPU picker."""
from __future__ import annotations

import subprocess
from pathlib import Path


def _cgroup_dir() -> Path | None:
    try:
        line = Path('/proc/self/cgroup').read_text().strip().splitlines()[0]
    except OSError:
        return None
    rel = line.split('::', 1)[-1] if '::' in line else line.split(':')[-1]
    p = Path('/sys/fs/cgroup') / rel.lstrip('/')
    while p != Path('/sys/fs/cgroup') and p != p.parent:
        mx = p / 'memory.max'
        if mx.exists() and mx.read_text().strip() != 'max':
            return p
        p = p.parent
    return None


def mem_status() -> dict:
    d = _cgroup_dir()
    if d is None:
        return dict(cgroup=None, max_gb=None, cur_gb=None, free_gb=None)
    mx = int((d / 'memory.max').read_text())
    cur = int((d / 'memory.current').read_text())
    return dict(cgroup=str(d), max_gb=mx / 2**30, cur_gb=cur / 2**30, free_gb=(mx - cur) / 2**30)


def check_mem(peak_gb: float, margin_gb: float = 60.0) -> dict:
    s = mem_status()
    if s['free_gb'] is not None and s['free_gb'] < peak_gb + margin_gb:
        raise SystemExit(f'memory guard: free {s["free_gb"]:.1f}G < peak {peak_gb:.1f}G + {margin_gb:.0f}G; not starting')
    return s


def emptiest_gpu() -> int:
    out = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True).stdout.strip().splitlines()
    rows = [tuple(int(v) for v in r.split(',')) for r in out]
    return min(rows, key=lambda r: r[1])[0]
