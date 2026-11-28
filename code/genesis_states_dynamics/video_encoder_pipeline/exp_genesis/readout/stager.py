"""Detached stager: moves the pipeline tasks from tasks_staged/ into VE/queue/tasks_pending/ once their dependencies exist.

Placeholders in the header line after=…: @EXTRACT:<dataset>:<ckpt> -> every the pipeline task name in VE/queue/{tasks_pending,
running,done,failed} matching ^50_genesis_<ds>_<ckpt>_extract.* where <ds> == dataset, or <ds> contains the dataset as a
'+'/'-'-separated token, or <ds> == 'all'.  A placeholder is resolved only after its match set has been stable for
--stable seconds (the pipeline may post shards one by one).  A task is released when all placeholders are resolved and every
plain dependency already exists in the queue or is released in the same pass (topological order).  Atomic: write
tasks_pending/.<name>.tmp then rename.  Exits when tasks_staged/ is empty (writes logs/STAGER_DONE) or after --max-hours
(writes logs/STAGER_TIMEOUT).

usage (detached): setsid nohup python3 stager.py > logs/stager.log 2>&1 < /dev/null & echo $! > logs/stager.pid
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
Q = HERE.parents[2] / 'queue'
STAGED = HERE / 'tasks_staged'
LOGS = HERE / 'logs'
PH = re.compile(r'@EXTRACT:(\w+):([\w]+)')


def queue_names():
    out = set()
    for d in ('tasks_pending', 'running', 'done', 'failed'):
        for p in (Q / d).glob('*.task'):
            out.add(p.stem)
    return out


def matches(names, dataset, ckpt):
    rx = re.compile(r'^50_genesis_(?P<ds>.+?)_' + re.escape(ckpt) + r'_extract.*$')
    out = []
    for n in names:
        m = rx.match(n)
        if not m:
            continue
        ds = m.group('ds')
        if ds == dataset or ds == 'all' or dataset in re.split(r'[+\-]', ds):
            out.append(n)
    return sorted(out)


def parse_header(text):
    first = text.split('\n', 1)[0]
    m = re.search(r'after=(\S*)', first)
    return first, (m.group(1).split(',') if m and m.group(1) else [])


def log(**kw):
    print(json.dumps(dict(t=time.strftime('%F %T'), **kw)), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--interval', type=int, default=60)
    ap.add_argument('--stable', type=int, default=600)
    ap.add_argument('--max-hours', type=float, default=96)
    ap.add_argument('--once', action='store_true')
    ap.add_argument('--queue', type=Path, default=None, help='test only: alternative queue dir')
    ap.add_argument('--staged', type=Path, default=None, help='test only: alternative staged dir')
    a = ap.parse_args()
    global Q, STAGED
    Q = a.queue or Q
    STAGED = a.staged or STAGED
    LOGS.mkdir(exist_ok=True)
    seen = {}
    t_end = time.time() + a.max_hours * 3600
    log(event='start', staged=len(list(STAGED.glob('*.task'))))
    while True:
        staged = {p.stem: p for p in sorted(STAGED.glob('*.task'))}
        if not staged:
            (LOGS / 'STAGER_DONE').write_text(time.strftime('%F %T') + '\n')
            log(event='done')
            return
        if time.time() > t_end:
            (LOGS / 'STAGER_TIMEOUT').write_text(time.strftime('%F %T') + f' remaining={sorted(staged)}\n')
            log(event='timeout', remaining=len(staged))
            return
        names = queue_names()
        now = time.time()
        resolved = {}
        for p in staged.values():
            for ds, ck in PH.findall(p.read_text().split('\n', 1)[0]):
                m = tuple(matches(names, ds, ck))
                if (ds, ck) not in seen or seen[(ds, ck)][0] != m:
                    seen[(ds, ck)] = (m, now)
                    if m:
                        log(event='match', dataset=ds, ckpt=ck, names=list(m))
                if m and now - seen[(ds, ck)][1] >= a.stable:
                    resolved[(ds, ck)] = m
        release, avail = [], set(names)
        changed = True
        while changed:
            changed = False
            for n, p in staged.items():
                if n in release:
                    continue
                text = p.read_text()
                first, deps = parse_header(text)
                ok, new_deps = True, []
                for d in deps:
                    m = PH.fullmatch(d)
                    if m:
                        r = resolved.get((m.group(1), m.group(2)))
                        if not r:
                            ok = False
                            break
                        new_deps += list(r)
                    elif d in avail:
                        new_deps.append(d)
                    else:
                        ok = False
                        break
                if ok:
                    release.append(n)
                    avail.add(n)
                    changed = True
        for n in release:
            p = staged[n]
            text = p.read_text()
            first, deps = parse_header(text)
            new = []
            for d in deps:
                m = PH.fullmatch(d)
                new += list(resolved[(m.group(1), m.group(2))]) if m else [d]
            first2 = re.sub(r'after=\S*', 'after=' + ','.join(new), first)
            body = first2 + '\n' + text.split('\n', 1)[1]
            tmp = Q / 'tasks_pending' / f'.{n}.tmp'
            tmp.write_text(body)
            tmp.replace(Q / 'tasks_pending' / f'{n}.task')
            p.unlink()
            log(event='released', task=n, after=new)
        if a.once:
            return
        time.sleep(a.interval)


if __name__ == '__main__':
    main()
