#!/usr/bin/env python3
"""File-based GPU task queue runner (full-PACO re-run, 2026-11-12).

Queue layout (QROOT = $QR_ROOT, default = $OUTPUT_ROOT, the run dir):
  queue/{pending,running,done,failed}/<NN>_<model>_<task>.sh   task scripts (NN = priority, small first)
  queue/state/<task>.json  running-task owner info;  queue/state/<task>.rc  exit code written by wrapper
  queue/state/runner_<key>.json  runner heartbeat;  queue/ledger.tsv  finished-task ledger
  queue/HOLD  keep running when queue is empty;  queue/STALL_ALERT  written on idle-with-pending
  queue/failed/<task>.reason  why a task failed (rc or dependency cascade)
  logs/<task>.log  task output;  logs/runner_<key>.log  runner log

Task header (first 40 lines):
  # GPUS: 1          0, 1 or 2 (default 1). 0 = CPU-only, no card.
  # WHERE: any|batch (default batch). Local runner only takes WHERE: any with GPUS <= 1.
  # AFTER: a,b       deps; each must be in done/. Name = file stem (with or without the NN_ prefix, .sh optional).
  # MEM_GB: 300      optional host-memory estimate; runner keeps sum <= QR_MEM_CAP_GB.

Env config:
  QR_ROOT, QR_KEY (runner identity), QR_MODE=job|local, QR_SLOTS (comma list of card ids, default
  $CUDA_VISIBLE_DEVICES), QR_THREADS_PER_GPU (job 22, local 4), QR_MEM_CAP_GB (0 = no cap),
  QR_LOCK (local: flock file held by each task for its lifetime), QR_SCAN_SEC (default 20),
  QR_STALL_MIN (default 20), QR_RECLAIM_MIN (heartbeat staleness to reclaim other runners' tasks, default 15),
  QR_RECLAIM_EVERY_SEC (default 60), QR_RESERVE_MIN (a ready 2-card task blocked this long stops 1-card tasks from starting, default 20).
"""
import fcntl
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time

ROOT = os.environ.get("QR_ROOT") or os.environ["OUTPUT_ROOT"]
Q = os.path.join(ROOT, "queue")
P, R, D, F = (os.path.join(Q, d) for d in ("pending", "running", "done", "failed"))
S = os.path.join(Q, "state")
LOGS = os.path.join(ROOT, "logs")
HOLD = os.path.join(Q, "HOLD")
STALL = os.path.join(Q, "STALL_ALERT")
LEDGER = os.path.join(Q, "ledger.tsv")
HOST = socket.gethostname()
MODE = os.environ.get("QR_MODE", "job")
KEY = os.environ.get("QR_KEY") or f"{MODE}_{HOST}_{os.environ.get('SLURM_JOB_ID', 'nojob')}"
_sl = os.environ.get("QR_SLOTS", os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
SLOTS = [s.strip() for s in _sl.split(",") if s.strip()]
TPG = int(os.environ.get("QR_THREADS_PER_GPU", "22" if MODE == "job" else "4"))
TPG = min(TPG, 22 if MODE == "job" else 4)
MEMCAP = float(os.environ.get("QR_MEM_CAP_GB", "0"))
LOCK = os.environ.get("QR_LOCK", "")
SCAN = float(os.environ.get("QR_SCAN_SEC", "20"))
STALL_MIN = float(os.environ.get("QR_STALL_MIN", "20"))
RECLAIM_MIN = float(os.environ.get("QR_RECLAIM_MIN", "15"))
RESERVE_MIN = float(os.environ.get("QR_RESERVE_MIN", "20"))
RECLAIM_EVERY = float(os.environ.get("QR_RECLAIM_EVERY_SEC", "60"))
MAX_CPU_TASKS = int(os.environ.get("QR_MAX_CPU_TASKS", "2"))
RLOG = os.path.join(LOGS, f"runner_{KEY}.log")
HB = os.path.join(S, f"runner_{KEY}.json")

for d in (P, R, D, F, S, LOGS):
    os.makedirs(d, exist_ok=True)


def now():
    return time.strftime("%F %T")


def log(msg):
    line = f"[{now()}] [{KEY}] {msg}"
    with open(RLOG, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def stem(fn):
    return fn[:-3] if fn.endswith(".sh") else fn


def short(name):
    return re.sub(r"^\d+_", "", name)


def listq(d):
    try:
        return sorted(stem(f) for f in os.listdir(d) if f.endswith(".sh"))
    except FileNotFoundError:
        return []


HDR = re.compile(r"^#\s*(GPUS|WHERE|AFTER|MEM_GB)\s*[:=]\s*(.*?)\s*$", re.I)


def parse_header(path):
    h = {"gpus": 1, "where": "batch", "after": [], "mem": 0.0, "err": None}
    try:
        with open(path, errors="replace") as f:
            lines = [next(f, "") for _ in range(40)]
    except OSError as e:
        h["err"] = f"unreadable: {e}"
        return h
    for ln in lines:
        m = HDR.match(ln)
        if not m:
            continue
        k, v = m.group(1).upper(), m.group(2)
        try:
            if k == "GPUS":
                h["gpus"] = int(v.split()[0])
            elif k == "WHERE":
                h["where"] = v.split()[0].lower()
            elif k == "AFTER":
                h["after"] += [stem(x.strip()) for x in re.split(r"[,\s]+", v) if x.strip()]
            elif k == "MEM_GB":
                h["mem"] = float(v.split()[0])
        except (ValueError, IndexError):
            h["err"] = f"bad header line: {ln.strip()}"
    if h["gpus"] not in (0, 1, 2):
        h["err"] = f"GPUS must be 0/1/2, got {h['gpus']}"
    if h["where"] not in ("any", "batch"):
        h["err"] = f"WHERE must be any|batch, got {h['where']}"
    return h


def find_dep(dep, snap):
    """Return state of dependency: done / waiting / failed / missing."""
    def hit(names):
        return any(n == dep or short(n) == dep or n == short(dep) for n in names)
    if hit(snap["done"]):
        return "done"
    if hit(snap["pending"]) or hit(snap["running"]):
        return "waiting"
    if hit(snap["failed"]):
        return "failed"
    return "missing"


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[-1].split()[0] != "Z"
    except OSError:
        return False


def reap():
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid == 0:
            return


def rjson(p):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return None


def wjson(p, obj):
    tmp = f"{p}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, p)


def rm(p):
    try:
        os.remove(p)
    except FileNotFoundError:
        pass


def ledger(name, info, rc, why=""):
    new = not os.path.exists(LEDGER)
    with open(LEDGER, "a") as f:
        if new:
            f.write("task\trunner\tcards\tstart\tend\trc\tnote\n")
        f.write(f"{name}\t{info.get('key', '-')}\t{info.get('cards', '-')}\t{info.get('start', '-')}\t{now()}\t{rc}\t{why}\n")


def fail_pending(name, why):
    """Move a pending task straight to failed/ (dependency cascade / bad header)."""
    try:
        os.rename(os.path.join(P, name + ".sh"), os.path.join(F, name + ".sh"))
    except OSError:
        return False
    with open(os.path.join(F, name + ".reason"), "w") as f:
        f.write(f"{now()} {why}\n")
    with open(os.path.join(LOGS, name + ".log"), "a") as f:
        f.write(f"[runner {now()}] NOT RUN -> failed/: {why}\n")
    ledger(name, {"key": KEY}, "skip", why)
    log(f"CASCADE_FAIL {name}: {why}")
    return True


def finish(name, info, rc, why=""):
    src = os.path.join(R, name + ".sh")
    dst = D if rc == 0 else F
    if os.path.exists(src):
        os.replace(src, os.path.join(dst, name + ".sh"))
    if rc == 0:
        rm(os.path.join(F, name + ".reason"))
    else:
        with open(os.path.join(F, name + ".reason"), "w") as f:
            f.write(f"{now()} exit code {rc} {why}\n")
    ledger(name, info, rc, why)
    rm(os.path.join(S, name + ".json"))
    rm(os.path.join(S, name + ".rc"))
    log(f"END {name} cards={info.get('cards')} rc={rc} {why}")


def requeue(name, why):
    try:
        os.rename(os.path.join(R, name + ".sh"), os.path.join(P, name + ".sh"))
    except OSError:
        return
    rm(os.path.join(S, name + ".json"))
    rm(os.path.join(S, name + ".rc"))
    with open(os.path.join(LOGS, name + ".log"), "a") as f:
        f.write(f"[runner {now()}] RECLAIMED back to pending/: {why}\n")
    log(f"RECLAIM {name} -> pending ({why})")


def read_rc(name):
    p = os.path.join(S, name + ".rc")
    if not os.path.exists(p):
        return None
    try:
        return int(open(p).read().strip() or "-1")
    except ValueError:
        return -1


_NOINFO = {}


def reclaim(st, startup):
    """Handle tasks in running/ that no live process owns.
    Own tasks (same KEY): at startup adopt if pid alive, else finish by rc file or send back to pending.
    Other runners' tasks: only if that runner's heartbeat is stale > RECLAIM_MIN (and, same host, pid dead)."""
    for name in listq(R):
        if name in st:
            continue
        info = rjson(os.path.join(S, name + ".json"))
        if info is None:
            t0 = _NOINFO.setdefault(name, time.time())
            if time.time() - t0 > RECLAIM_MIN * 60:
                _NOINFO.pop(name, None)
                requeue(name, "no owner state")
            continue
        _NOINFO.pop(name, None)
        owner = info.get("key")
        if owner == KEY:
            if startup and info.get("host") == HOST and pid_alive(info["pid"]):
                st[name] = info
                log(f"ADOPT {name} pid={info['pid']} cards={info.get('cards')}")
                continue
            rc = read_rc(name)
            if rc is not None:
                finish(name, info, rc, "(finished while runner was down)")
            else:
                requeue(name, f"owner process pid={info.get('pid')} gone")
            continue
        hb = rjson(os.path.join(S, f"runner_{owner}.json"))
        stale = hb is None or time.time() - hb.get("ts", 0) > RECLAIM_MIN * 60 or hb.get("exited")
        if not stale:
            continue
        if info.get("host") == HOST and pid_alive(info["pid"]):
            continue
        if info.get("host") != HOST and not (hb and hb.get("exited")):
            if hb is not None and time.time() - hb.get("ts", 0) < 2 * RECLAIM_MIN * 60:
                continue
        rc = read_rc(name)
        if rc is not None:
            finish(name, info, rc, f"(owner runner {owner} gone)")
        else:
            requeue(name, f"owner runner {owner} heartbeat stale")


def check_running(st):
    for name, info in list(st.items()):
        rc = read_rc(name)
        if rc is not None:
            finish(name, info, rc)
            del st[name]
        elif not pid_alive(info["pid"]):
            time.sleep(1)
            rc = read_rc(name)
            finish(name, info, -9 if rc is None else rc, "" if rc is not None else "(process vanished, no rc)")
            del st[name]


WRAP = ('echo "[runner] start $(date +%F_%T) host=$(hostname) runner=$QR_RUNNER CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES '
        'OMP_NUM_THREADS=$OMP_NUM_THREADS" >>"$2"; '
        'bash "$1" >>"$2" 2>&1; rc=$?; '
        'echo "[runner] end $(date +%F_%T) rc=$rc" >>"$2"; echo $rc > "$3.tmp"; mv -f "$3.tmp" "$3"')


def launch(name, h, cards):
    src, dst = os.path.join(P, name + ".sh"), os.path.join(R, name + ".sh")
    lockfd = None
    if LOCK and h["gpus"] > 0:
        lockfd = os.open(LOCK, os.O_RDWR | os.O_CREAT, 0o664)
        try:
            fcntl.flock(lockfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(lockfd)
            return None
    try:
        os.rename(src, dst)
    except OSError:
        if lockfd is not None:
            os.close(lockfd)
        return None
    rm(os.path.join(S, name + ".rc"))
    th = str(max(1, TPG * max(1, h["gpus"])) if h["gpus"] > 0 else TPG)
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES=",".join(cards), OMP_NUM_THREADS=th, MKL_NUM_THREADS=th,
               OPENBLAS_NUM_THREADS=th, NUMEXPR_NUM_THREADS=th, VECLIB_MAXIMUM_THREADS=th,
               QR_THREADS=th, QR_TASK=name, QR_RUNNER=KEY, QR_ROOT=ROOT,
               QR_NUM_WORKERS=str(min(4, int(th))) if MODE == "local" else str(min(16, int(th))))
    logf = os.path.join(LOGS, name + ".log")
    rcf = os.path.join(S, name + ".rc")
    p = subprocess.Popen(["bash", "-c", WRAP, "_", dst, logf, rcf], env=env, cwd=ROOT,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True, pass_fds=(lockfd,) if lockfd is not None else ())
    if lockfd is not None:
        os.close(lockfd)
    info = dict(pid=p.pid, key=KEY, host=HOST, cards=",".join(cards) or "-", gpus=h["gpus"], mem=h["mem"],
                start=now(), start_ts=time.time(), job=os.environ.get("SLURM_JOB_ID", ""))
    wjson(os.path.join(S, name + ".json"), info)
    log(f"START {name} cards={info['cards']} threads={th} pid={p.pid}")
    return info


def snapshot():
    return {k: listq(d) for k, d in (("pending", P), ("running", R), ("done", D), ("failed", F))}


def eligible_here(h):
    if MODE == "local":
        return h["where"] == "any" and h["gpus"] <= 1
    return h["gpus"] <= len(SLOTS)


_RES = {}


def schedule(st, snap):
    """Launch ready tasks. Returns (#ready-but-not-started, reasons for blocked pending)."""
    busy = {c for i in st.values() for c in (i["cards"].split(",") if i["cards"] != "-" else [])}
    free = [c for c in SLOTS if c not in busy]
    ncpu = sum(1 for i in st.values() if i["gpus"] == 0)
    memused = sum(float(i.get("mem", 0)) for i in st.values())
    blocked = {}
    reserve = False
    for name in snap["pending"]:
        h = parse_header(os.path.join(P, name + ".sh"))
        if h["err"]:
            fail_pending(name, f"header error: {h['err']}")
            continue
        if MODE == "job" and h["gpus"] > len(SLOTS):
            fail_pending(name, f"needs {h['gpus']} cards, job has {len(SLOTS)}")
            continue
        dstate = {d: find_dep(d, snap) for d in h["after"]}
        bad = [d for d, s in dstate.items() if s == "failed"]
        if bad:
            fail_pending(name, f"dependency failed: {','.join(bad)}")
            continue
        waiting = [d for d, s in dstate.items() if s != "done"]
        if waiting:
            miss = [d for d in waiting if dstate[d] == "missing"]
            blocked[name] = "waiting deps " + ",".join(waiting) + (f" (not found anywhere: {','.join(miss)})" if miss else "")
            continue
        if not eligible_here(h):
            blocked[name] = f"not eligible on {MODE} runner (WHERE={h['where']} GPUS={h['gpus']})"
            continue
        if MEMCAP and memused + h["mem"] > MEMCAP:
            blocked[name] = f"mem cap {memused}+{h['mem']}>{MEMCAP}"
            continue
        if h["gpus"] == 0:
            if ncpu >= MAX_CPU_TASKS:
                blocked[name] = "cpu-task cap"
                continue
            if launch(name, h, []) is not None:
                info = rjson(os.path.join(S, name + ".json"))
                st[name] = info
                ncpu += 1
                memused += h["mem"]
            continue
        if len(free) < h["gpus"]:
            blocked[name] = f"needs {h['gpus']} free cards, {len(free)} free"
            if h["gpus"] >= 2:
                t0 = _RES.setdefault(name, time.time())
                if time.time() - t0 > RESERVE_MIN * 60:
                    reserve = True
            continue
        if reserve:
            blocked[name] = "held back: a 2-card task is waiting for cards"
            continue
        cards = free[:h["gpus"]]
        info = launch(name, h, cards)
        if info is not None:
            st[name] = info
            free = free[h["gpus"]:]
            memused += h["mem"]
            _RES.pop(name, None)
    return blocked


_STALL = {"since": None, "alerted": False}


def stall_check(snap, blocked):
    """pending non-empty and no task running anywhere for > STALL_MIN -> STALL_ALERT."""
    if snap["pending"] and not snap["running"]:
        if _STALL["since"] is None:
            _STALL["since"] = time.time()
        idle = (time.time() - _STALL["since"]) / 60
        if idle > STALL_MIN and not _STALL["alerted"]:
            lines = [f"{now()} STALL: {len(snap['pending'])} pending, 0 running for {idle:.0f} min (runner {KEY})"]
            lines += [f"  {n}: {blocked.get(n, 'not blocked by this runner (eligible elsewhere?)')}" for n in snap["pending"]]
            with open(STALL, "w") as f:
                f.write("\n".join(lines) + "\n")
            with open(os.path.join(Q, "STALL_HISTORY.log"), "a") as f:
                f.write("\n".join(lines) + "\n")
            log("WARNING STALL_ALERT written: " + lines[0])
            for ln in lines[1:]:
                log("WARNING " + ln.strip())
            _STALL["alerted"] = True
    else:
        if _STALL["alerted"]:
            log("stall cleared")
            rm(STALL)
        _STALL.update(since=None, alerted=False)


def heartbeat(st, exited=False):
    wjson(HB, dict(key=KEY, host=HOST, pid=os.getpid(), mode=MODE, slots=SLOTS, job=os.environ.get("SLURM_JOB_ID", ""),
                   running=sorted(st), ts=time.time(), time=now(), exited=exited))


def should_exit(st, snap):
    if os.path.exists(HOLD) or st:
        return False
    if MODE == "local":
        for name in snap["pending"]:
            h = parse_header(os.path.join(P, name + ".sh"))
            if eligible_here(h):
                return False
        return True
    return not snap["pending"] and not snap["running"]


_TERM = {"sig": None}


def on_term(sig, frm):
    _TERM["sig"] = sig


def shutdown(st):
    log(f"signal {_TERM['sig']}: stopping {len(st)} task(s) and returning them to pending/")
    for name, info in st.items():
        try:
            os.killpg(info["pid"], signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
    t0 = time.time()
    while time.time() - t0 < 20 and any(pid_alive(i["pid"]) for i in st.values()):
        reap()
        time.sleep(1)
    for name, info in st.items():
        try:
            os.killpg(info["pid"], signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        requeue(name, f"runner got signal {_TERM['sig']} (job end / cancel)")
    heartbeat({}, exited=True)


def main():
    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    if MODE == "job" and len(SLOTS) < 1:
        log("no GPU slots; exit")
        return 2
    log(f"runner start mode={MODE} host={HOST} slots={SLOTS} threads/gpu={TPG} memcap={MEMCAP} lock={LOCK or '-'} pid={os.getpid()}")
    st = {}
    reclaim(st, startup=True)
    last_reclaim = time.time()
    last_blocked_log = 0.0
    while True:
        if _TERM["sig"] is not None:
            shutdown(st)
            return 143
        reap()
        check_running(st)
        if time.time() - last_reclaim > RECLAIM_EVERY:
            reclaim(st, startup=False)
            last_reclaim = time.time()
        snap = snapshot()
        blocked = schedule(st, snap)
        snap = snapshot()
        heartbeat(st)
        stall_check(snap, blocked)
        if blocked and time.time() - last_blocked_log > 1800:
            log(f"status: running={sorted(st)} pending_blocked={len(blocked)}: " +
                "; ".join(f"{k}: {v}" for k, v in list(blocked.items())[:8]))
            last_blocked_log = time.time()
        if should_exit(st, snap):
            log("queue empty and no HOLD -> exit")
            heartbeat(st, exited=True)
            return 0
        for _ in range(int(SCAN)):
            if _TERM["sig"] is not None:
                break
            time.sleep(1)
            reap()


if __name__ == "__main__":
    sys.exit(main())
