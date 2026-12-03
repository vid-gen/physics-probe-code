#!/usr/bin/env python3
"""Queue runner for reverse_view_and_material_controls (copied from temporal_and_shape_controls/bin/runner.py, 2026-11-08 evening; default T path changed, + missing-dependency / deadlock-under-HOLD warnings).

Protocol (plan.txt section 3):
  pending/*.sh with header lines
      # GPU_MEM_GB=<n>   # HOST_MEM_GB=<n>   # OWNER=<X>
  - every SCAN_SEC, sort pending/ by name, launch every task that fits:
      declared GPU mem on card + task <= GPU_CAP (70), total HOST_MEM <= HOST_CAP (800)
      GPU_MEM_GB=0 -> no card (CUDA_VISIBLE_DEVICES="")
  - mv -> running/, CUDA_VISIBLE_DEVICES=<card>, OMP/MKL=6, log -> T/logs/<name>.log
  - on exit mv -> done/ or failed/, append ledger.tsv
  - exit when T/queue/STOP exists and running/ empty, or idle (nothing pending/running) > IDLE_EXIT_H

Robustness:
  - each task runs via a bash wrapper that writes its exit code to state/<name>.rc,
    so a restarted runner can still finish bookkeeping of tasks it did not launch.
  - state/<name>.json holds card / mem / pid / start of running tasks.
  - hot reload: T/queue/runner.conf (KEY=VALUE) is re-read every round; if this file's
    mtime changes the runner os.execv()s itself (same PID, children keep running).
  - a pending file must be older than MIN_AGE_SEC (avoid half-written files);
    submitters should write to a tmp name and mv into pending/.
"""
import json, os, platform, re, shutil, signal, subprocess, sys, time

T = os.environ.get("PR_T", os.path.join(os.environ.get('DATA_ROOT', '.'), "reverse_view_and_material_controls"))
Q = os.path.join(T, "queue")
P, R, D, F, S = (os.path.join(Q, x) for x in ("pending", "running", "done", "failed", "state"))
LOGS = os.path.join(T, "logs")
LEDGER = os.path.join(Q, "ledger.tsv")
NODE = os.environ.get("PR_NODE") or platform.node()
MODE = os.environ.get("PR_MODE", "job")
CONF = os.path.join(Q, "runner.conf" if MODE == "job" else "runner_interactive.conf")
LEGACY_NODE = "__none__"
if MODE == "job":
    RLOG = os.path.join(Q, "runner.log" if NODE == LEGACY_NODE else f"runner_{NODE}.log")
else:
    RLOG = os.path.join(LOGS, "runner_interactive.log")
BLACKLIST = os.path.join(S, f"_blacklist_{NODE}.txt")
SELF = os.path.abspath(__file__)

DEFAULTS = dict(GPU_CAP=70.0, HOST_CAP=800.0, SCAN_SEC=30.0, IDLE_EXIT_H=4.0,
                MAX_TASKS=18, MIN_AGE_SEC=10.0, THREADS=6, PAUSE=0,
                FREE_MARGIN_GB=2.0, RECENT_SEC=180.0, FAIR=1, EXIT_IDLE_MIN=20.0, EXCLUDE_REGEX="", ALIVE_SEC=180.0, BIG_GB=25.0, STARVE_MIN=15.0, RESERVE_MAX=2,
                TASK_HOST_MAX=1e9, RSS_KILL_GB=1e9, ANON_KILL_GB=1e9, MIN_REMAIN_H=0.0, NICE=0,
                SKIP_REGEX="", TEMP_LOG_MIN=0.0,
                ONLY_REGEX="")


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    with open(RLOG, "a") as f:
        f.write(f"[{now()}] {msg}\n")


def read_conf():
    c = dict(DEFAULTS)
    if os.path.exists(CONF):
        for line in open(CONF):
            line = line.split("#", 1)[0].strip()
            if "=" in line:
                k, v = (x.strip() for x in line.split("=", 1))
                if k in c:
                    try:
                        c[k] = v if isinstance(DEFAULTS[k], str) else type(DEFAULTS[k])(float(v))
                    except ValueError:
                        pass
    for k in c:
        v = os.environ.get("PRC_" + k)
        if v is not None:
            try:
                c[k] = v if isinstance(DEFAULTS[k], str) else type(DEFAULTS[k])(float(v))
            except ValueError:
                pass
    return c


HDR = re.compile(r"^#\s*(GPU_MEM_GB|HOST_MEM_GB|OWNER|AFTER|AFTER_TASK|DEPENDS)\s*=\s*(\S+)")


def parse_header(path):
    h = {}
    try:
        with open(path, errors="replace") as f:
            for i, line in enumerate(f):
                if i > 40:
                    break
                m = HDR.match(line.strip())
                if m:
                    h[m.group(1)] = m.group(2)
    except OSError:
        return None
    try:
        return dict(gpu=float(h["GPU_MEM_GB"]), host=float(h["HOST_MEM_GB"]), owner=h.get("OWNER", "?"),
                    after=[x for x in h.get("AFTER", "").split(",") if x]
                    + [x for x in h.get("DEPENDS", "").split(";") if x],
                    after_task=[x for x in h.get("AFTER_TASK", "").split(",") if x])
    except (KeyError, ValueError):
        return None


_MISSING = set()


def deps_state(h):
    """optional headers (extension): AFTER=<path or glob>[,...] must exist; AFTER_TASK=<task>[,...] must be in done/.
    returns 'ok', 'wait' or 'fail' (a dependency task ended in failed/)."""
    import glob as _g
    for t in h.get("after_task", []):
        t = t[:-3] if t.endswith(".sh") else t
        if os.path.exists(os.path.join(F, t + ".sh")):
            return "fail"
        if not os.path.exists(os.path.join(D, t + ".sh")):
            if not any(os.path.exists(os.path.join(Q, d, t + ".sh")) for d in ("pending", "running", "cancelled")) \
                    and t not in _MISSING:
                _MISSING.add(t)
                log(f"MISSING_DEP: AFTER_TASK name '{t}' exists in no queue directory (pending/running/done/failed/cancelled)")
                with open(os.path.join(Q, "MISSING_DEPS.txt"), "a") as _f:
                    _f.write(f"{now()}\t{t}\n")
            if os.path.exists(os.path.join(Q, "cancelled", t + ".sh")):
                return "fail"
            return "wait"
    for pth in h.get("after", []):
        if not _g.glob(pth):
            return "wait"
    return "ok"


def cards():
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    return [x for x in cvd.split(",") if x != ""]


def smi_free():
    """free MiB per card id (as in CUDA_VISIBLE_DEVICES), {} on failure."""
    out = {}
    for c in cards():
        try:
            r = subprocess.run(["nvidia-smi", "-i", c, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=20)
            out[c] = float(r.stdout.strip().splitlines()[0]) / 1024.0
        except Exception:
            pass
    return out


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        with open(f"/proc/{pid}/stat") as f:
            if f.read().split(")")[-1].split()[0] == "Z":
                return False
    except OSError:
        return False
    return True


def reap():
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid == 0:
            return


def load_running():
    st = {}
    for fn in os.listdir(S):
        if fn.endswith(".json") and not fn.startswith("_"):
            try:
                d = json.load(open(os.path.join(S, fn)))
            except Exception:
                continue
            owner_node = d.get("node")
            mine = (owner_node == NODE) if owner_node else (MODE == "job" and NODE == LEGACY_NODE)
            if mine:
                st[fn[:-5]] = d
    return st


def finish(name, info, rc):
    src = os.path.join(R, name + ".sh")
    dst_dir = D if rc == 0 else F
    if os.path.exists(src):
        shutil.move(src, os.path.join(dst_dir, name + ".sh"))
    end = now()
    new = not os.path.exists(LEDGER)
    with open(LEDGER, "a") as f:
        if new:
            f.write("task\tcard\tstart\tend\trc\towner\tgpu_mem_gb\thost_mem_gb\tnode\n")
        f.write(f"{name}\t{info.get('card','-')}\t{info['start']}\t{end}\t{rc}\t{info.get('owner','?')}\t"
                f"{info.get('gpu',0)}\t{info.get('host',0)}\t{info.get('node', NODE)}\n")
    for ext in (".json", ".rc"):
        try:
            os.remove(os.path.join(S, name + ext))
        except FileNotFoundError:
            pass
    log(f"END {name} card={info.get('card','-')} rc={rc}")


def check_running(st):
    for name, info in list(st.items()):
        rcf = os.path.join(S, name + ".rc")
        if os.path.exists(rcf):
            try:
                rc = int(open(rcf).read().strip() or "-1")
            except ValueError:
                rc = -1
            finish(name, info, rc)
            del st[name]
        elif not pid_alive(info["pid"]):
            time.sleep(1)
            if os.path.exists(rcf):
                continue
            finish(name, info, -9)
            del st[name]


def launch(name, path, h, card, conf):
    dst = os.path.join(R, name + ".sh")
    try:
        os.rename(path, dst)
    except (FileNotFoundError, OSError):
        log(f"CLAIM_LOST {name} (taken by another runner)")
        return None
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = card if card is not None else ""
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    th = str(int(conf["THREADS"]))
    env["OMP_NUM_THREADS"] = th
    env["MKL_NUM_THREADS"] = th
    env["OPENBLAS_NUM_THREADS"] = th
    env["PR_TASK"] = name
    logf = os.path.join(LOGS, name + ".log")
    rcf = os.path.join(S, name + ".rc")
    wrapper = ('echo "[runner] start $(date +%F_%T) host=$(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >>"$2"; '
               'bash "$1" >>"$2" 2>&1; rc=$?; '
               'echo "[runner] end $(date +%F_%T) rc=$rc" >>"$2"; echo $rc > "$3.tmp"; mv "$3.tmp" "$3"')
    prefix = []
    if MODE == "interactive":
        cpus = task_cpus()
        if cpus:
            prefix += ["taskset", "-c", cpus]
        if int(conf["NICE"]):
            prefix += ["nice", "-n", str(int(conf["NICE"]))]
    p = subprocess.Popen(prefix + ["bash", "-c", wrapper, "_", dst, logf, rcf], env=env, cwd=T,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)
    info = dict(pid=p.pid, card=card if card is not None else "-", gpu=h["gpu"], host=h["host"],
                owner=h["owner"], start=now(), start_ts=time.time(), node=NODE, mode=MODE)
    with open(os.path.join(S, name + ".json"), "w") as f:
        json.dump(info, f)
    log(f"START {name} card={info['card']} gpu={h['gpu']} host={h['host']} owner={h['owner']} pid={p.pid}")
    return info


def ordered_pending(st, conf):
    """filename order (= plan rule); with FAIR=1, inside each priority level (first '_' field) the owners are
    interleaved round-robin, starting with the owner that currently has the fewest running tasks."""
    files = sorted(x for x in os.listdir(P) if x.endswith(".sh"))
    if not conf.get("FAIR"):
        return files
    running = {}
    for info in st.values():
        running[info.get("owner", "?")] = running.get(info.get("owner", "?"), 0) + 1
    out, levels = [], {}
    for fn in files:
        levels.setdefault(fn.split("_", 1)[0], []).append(fn)
    for lev in sorted(levels):
        by_owner = {}
        for fn in levels[lev]:
            h = parse_header(os.path.join(P, fn))
            by_owner.setdefault((h or {}).get("owner", "?"), []).append(fn)
        owners = sorted(by_owner, key=lambda o: (running.get(o, 0), o))
        i = 0
        while any(by_owner.values()):
            for o in owners:
                if len(by_owner[o]) > i:
                    out.append(by_owner[o][i])
            i += 1
            if all(len(v) <= i for v in by_owner.values()):
                break
    return out


RES_FILE = os.path.join(S, f"_reservations_{NODE}.json")


def reserved_elsewhere():
    """task names currently reserved by runners on other nodes (so two runners never drain cards for the same task)."""
    out = {}
    for fn in os.listdir(S):
        if fn.startswith("_reservations") and fn.endswith(".json") and fn != os.path.basename(RES_FILE):
            try:
                d = json.load(open(os.path.join(S, fn)))
                if time.time() - os.path.getmtime(os.path.join(S, fn)) < 600:
                    node = fn[len("_reservations_"):-5] if fn.startswith("_reservations_") else LEGACY_NODE
                    for n in d.get("reserved", {}).values():
                        out[n] = node
            except Exception:
                pass
    return out


def task_cpus():
    """allowed CPUs minus 2 physical cores (4 logical: the 2 lowest of each hyperthread half) kept for the user."""
    allowed = sorted(os.sched_getaffinity(0))
    if len(allowed) < 8:
        return ""
    half = len(allowed) // 2
    keep = set(allowed[:2] + allowed[half:half + 2])
    return ",".join(str(c) for c in allowed if c not in keep)


_REMAIN = {"t": 0.0, "h": 1e9}


def remaining_hours():
    if time.time() - _REMAIN["t"] < 120:
        return _REMAIN["h"]
    jid = os.environ.get("PR_SLURM_JOB_ID") or os.environ.get("SLURM_JOB_ID")
    h = 1e9
    try:
        out = subprocess.run(["squeue", "-h", "-j", str(jid), "-o", "%L"], capture_output=True, text=True,
                             timeout=30).stdout.strip()
        if out and out not in ("UNLIMITED", "NOT_SET", "INVALID"):
            days = 0
            if "-" in out:
                d, out = out.split("-", 1)
                days = int(d)
            parts = [int(x) for x in out.split(":")]
            while len(parts) < 3:
                parts = [0] + parts
            h = days * 24 + parts[0] + parts[1] / 60 + parts[2] / 3600
        elif not out:
            h = 0.0
    except Exception:
        h = _REMAIN["h"]
    _REMAIN.update(t=time.time(), h=h)
    return h


def accepting(conf):
    h = remaining_hours()
    if h < conf["MIN_REMAIN_H"]:
        if not _REMAIN.get("warned"):
            log(f"remaining job time {h:.2f} h < {conf['MIN_REMAIN_H']} h -> not accepting new tasks")
            _REMAIN["warned"] = True
        return False
    return True


_PAGE = os.sysconf("SC_PAGE_SIZE")


def session_rss_gb(sid):
    tot = 0
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat") as f:
                fields = f.read().rsplit(")", 1)[1].split()
            if int(fields[3]) != sid:
                continue
            with open(f"/proc/{d}/statm") as f:
                tot += int(f.read().split()[1]) * _PAGE
        except (OSError, IndexError, ValueError):
            continue
    return tot / 2**30


def cgroup_anon_gb():
    try:
        rel = open("/proc/self/cgroup").read().strip().split("::", 1)[1]
        path = "/sys/fs/cgroup" + rel
        while path.count("/") > 3:
            mm = os.path.join(path, "memory.max")
            if os.path.exists(mm) and open(mm).read().strip() != "max":
                for line in open(os.path.join(path, "memory.stat")):
                    if line.startswith("anon "):
                        return int(line.split()[1]) / 2**30
            path = os.path.dirname(path)
    except Exception:
        pass
    return 0.0


def requeue(name, info, why):
    """kill a task's whole session and put its script back into pending/ (used by RSS guard and on exit)."""
    pid = int(info["pid"])
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            break
        for _ in range(20):
            if not pid_alive(pid):
                break
            time.sleep(0.5)
    reap()
    src = os.path.join(R, name + ".sh")
    if os.path.exists(src):
        os.rename(src, os.path.join(P, name + ".sh"))
    for ext in (".json", ".rc"):
        try:
            os.remove(os.path.join(S, name + ext))
        except FileNotFoundError:
            pass
    with open(os.path.join(LOGS, name + ".log"), "a") as f:
        f.write(f"[runner {NODE}] {now()} killed and re-queued: {why}\n")
    with open(LEDGER, "a") as f:
        f.write(f"{name}\t{info.get('card','-')}\t{info['start']}\t{now()}\trequeued\t{info.get('owner','?')}\t"
                f"{info.get('gpu',0)}\t{info.get('host',0)}\t{NODE}\n")
    log(f"REQUEUE {name}: {why}")


def guard(st, conf):
    if not st:
        return
    rss = {n: session_rss_gb(int(i["pid"])) for n, i in st.items()}
    tot = sum(rss.values())
    anon = cgroup_anon_gb()
    if tot > conf["RSS_KILL_GB"] or anon > conf["ANON_KILL_GB"]:
        newest = max(st, key=lambda n: st[n].get("start_ts", 0))
        requeue(newest, st[newest], f"memory guard: task RSS sum {tot:.1f} GB (limit {conf['RSS_KILL_GB']}), "
                                    f"cgroup anon {anon:.1f} GB (limit {conf['ANON_KILL_GB']}); this task RSS {rss[newest]:.1f} GB")
        with open(BLACKLIST, "a") as f:
            f.write(newest + "\n")
        del st[newest]
    _GUARD["last"] = {"rss": round(tot, 1), "anon": round(anon, 1)}


_GUARD = {"last": {}, "temp_t": 0.0}


def temp_log(conf):
    if conf["TEMP_LOG_MIN"] <= 0 or time.time() - _GUARD["temp_t"] < conf["TEMP_LOG_MIN"] * 60:
        return
    _GUARD["temp_t"] = time.time()
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=uuid,temperature.gpu,clocks.sm,power.draw,utilization.gpu,memory.used,"
                            "clocks_throttle_reasons.active", "--format=csv,noheader"], capture_output=True, text=True,
                           timeout=20).stdout.strip()
    except Exception as e:
        q = repr(e)
    log(f"STATUS gpu: {q} | guard {_GUARD['last']} | remain {remaining_hours():.2f} h")


def _load_res():
    try:
        d = json.load(open(RES_FILE))
        return d.get("blocked", {}), d.get("reserved", {})
    except Exception:
        return {}, {}


def _save_res(blocked, reserved):
    tmp = RES_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"blocked": blocked, "reserved": reserved, "at": now()}, f, indent=1)
    os.replace(tmp, RES_FILE)


def schedule(st, conf):
    """Anti-starvation (17:45): a GPU task with GPU_MEM_GB >= BIG_GB that is runnable (deps ok, host ok) but has found no
    card with enough declared headroom for > STARVE_MIN minutes gets a reserved card (the card with the least declared
    usage among non-reserved cards). No new task is started on a reserved card except the task it is reserved for, which
    starts as soon as running tasks there have released enough memory. At most RESERVE_MAX cards are reserved at a time.
    Nothing running is ever killed. 'blocked since' = first scan where it was blocked (or its file mtime if it has no
    AFTER/AFTER_TASK dependency)."""
    if conf["PAUSE"]:
        return
    cl = cards()
    used = {c: 0.0 for c in cl}
    host_used = 0.0
    for info in st.values():
        if info.get("card") in used:
            used[info["card"]] += info["gpu"]
        host_used += info["host"]
    free = None
    tnow = time.time()
    blocked, reserved = _load_res()
    pend = set(x[:-3] for x in os.listdir(P) if x.endswith(".sh"))
    blocked = {k: v for k, v in blocked.items() if k in pend}
    reserved = {c: n for c, n in reserved.items() if n in pend and c in used}
    res_cards = set(reserved)
    res_names = {n: c for c, n in reserved.items()}
    blacklist = set()
    if MODE == "interactive":
        if not accepting(conf):
            return
        try:
            blacklist = set(x.strip() for x in open(BLACKLIST) if x.strip())
        except FileNotFoundError:
            pass
    other_res = reserved_elsewhere()
    for c, n in list(reserved.items()):
        if n in other_res and other_res[n] < NODE:
            log(f"UNRESERVE card={c} {n}: also reserved by {other_res[n]}")
            reserved.pop(c)
            res_cards.discard(c)
            res_names.pop(n, None)
    order = ordered_pending(st, conf)
    order = [fn for fn in order if fn[:-3] in res_names] + [fn for fn in order if fn[:-3] not in res_names]
    starving = []
    for fn in order:
        if not fn.endswith(".sh"):
            continue
        path = os.path.join(P, fn)
        try:
            mt = os.path.getmtime(path)
            if tnow - mt < conf["MIN_AGE_SEC"]:
                continue
        except OSError:
            continue
        h = parse_header(path)
        if h is None:
            log(f"BAD_HEADER {fn} -> failed/")
            shutil.move(path, os.path.join(F, fn))
            continue
        ds = deps_state(h)
        if ds == "fail":
            log(f"DEP_FAILED {fn} -> failed/")
            shutil.move(path, os.path.join(F, fn))
            continue
        if ds == "wait":
            continue
        if host_used + h["host"] > conf["HOST_CAP"]:
            continue
        name = fn[:-3]
        if only_re(conf) and not re.search(only_re(conf), fn):
            continue
        if not only_re(conf) and conf["EXCLUDE_REGEX"] and re.search(conf["EXCLUDE_REGEX"], fn):
            continue
        if MODE == "interactive":
            if h["host"] > conf["TASK_HOST_MAX"] or name in blacklist:
                continue
            if conf["SKIP_REGEX"] and re.search(conf["SKIP_REGEX"], name, re.I):
                continue
        cap = conf["MAX_TASKS"] if name in res_names else conf["MAX_TASKS"] - len(reserved)
        slots_full = len(st) >= cap
        if slots_full and not (h["gpu"] >= conf["BIG_GB"]):
            continue
        if h["gpu"] <= 0:
            inf = launch(name, path, h, None, conf)
            if inf is not None:
                st[name] = inf
                host_used += h["host"]
            continue
        if free is None:
            free = smi_free()
            for _n, _i in st.items():
                _c = _i.get("card")
                if _c in free and tnow - float(_i.get("start_ts", 0)) < conf["RECENT_SEC"]:
                    free[_c] -= float(_i.get("gpu", 0))
        if name in res_names:
            cands = [res_names[name]]
        else:
            cands = [c for c in sorted(cl, key=lambda c: used[c]) if c not in res_cards]
        best = None
        for c in ([] if slots_full else cands):
            if used[c] + h["gpu"] > conf["GPU_CAP"]:
                continue
            if c in free and free[c] < h["gpu"] + conf["FREE_MARGIN_GB"]:
                if not _EX.get(("lowfree", name, c)):
                    log(f"LOW_REAL_FREE card={c} free~{free[c]:.1f}G < {h['gpu']:.0f}+{conf['FREE_MARGIN_GB']:.0f}G for {name} (declared used {used[c]:.0f}) -> skip card")
                    _EX[("lowfree", name, c)] = True
                continue
            best = c
            break
        if best is None:
            if h["gpu"] >= conf["BIG_GB"] and name not in res_names and name not in other_res:
                if name not in blocked:
                    blocked[name] = mt if not (h.get("after") or h.get("after_task")) else tnow
                waited = (tnow - blocked[name]) / 60.0
                if waited > conf["STARVE_MIN"]:
                    starving.append((fn.split("_", 1)[0], -waited, name, h["gpu"]))
            continue
        inf = launch(name, path, h, best, conf)
        if inf is None:
            continue
        st[name] = inf
        if name in res_names:
            log(f"RESERVED_START {name} card={best}")
            reserved.pop(res_names.pop(name), None)
            res_cards.discard(best)
        blocked.pop(name, None)
        used[best] += h["gpu"]
        if best in free:
            free[best] -= h["gpu"]
        host_used += h["host"]
    for _lev, negw, name, g in sorted(starving):
        if len(reserved) >= conf["RESERVE_MAX"] or name in res_names or name in st:
            continue
        pool = [c for c in cl if c not in res_cards]
        if not pool:
            break
        c = min(pool, key=lambda c: used[c])
        reserved[c] = name
        res_cards.add(c)
        res_names[name] = c
        log(f"RESERVE card={c} for {name} (gpu={g}, blocked {-negw:.0f} min, card declared {used[c]:.0f})")
    _save_res(blocked, reserved)


ALIVE = os.path.join(S, f"_alive_{NODE}.json")
ONLY = os.environ.get("PR_ONLY_REGEX", "")


def only_re(conf=None):
    v = (conf or {}).get("ONLY_REGEX", "")
    if v == "NONE":
        return ""
    return v or ONLY
CSTAGED = os.path.join(T, "C/tasks/staged")
BWATCH = os.path.join(T, "B/pipeline")
BPY = os.path.expanduser("~/miniforge3/envs/diffusion_encoder/bin/python")
_EX = {"idle_since": None, "dead_since": None, "bcache": (0.0, 1), "tail_logged": False}


def heartbeat(st):
    tmp = ALIVE + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"node": NODE, "mode": MODE, "pid": os.getpid(), "job": os.environ.get("SLURM_JOB_ID"),
                   "n_running": len(st), "at": now()}, f)
    os.replace(tmp, ALIVE)


def other_batch_alive(conf):
    for fn in os.listdir(S):
        if fn.startswith("_alive_") and fn.endswith(".json") and fn != os.path.basename(ALIVE):
            p = os.path.join(S, fn)
            try:
                if time.time() - os.path.getmtime(p) < conf["ALIVE_SEC"] and json.load(open(p)).get("mode") == "job":
                    return True
            except Exception:
                pass
    return False


def ready_pending(conf=None):
    out = []
    ex = (conf or {}).get("EXCLUDE_REGEX", "") if not only_re(conf) else ""
    for fn in sorted(os.listdir(P)):
        if not fn.endswith(".sh"):
            continue
        if only_re(conf) and not re.search(only_re(conf), fn):
            continue
        if ex and re.search(ex, fn):
            continue
        h = parse_header(os.path.join(P, fn))
        if h is not None and deps_state(h) == "ok":
            out.append(fn)
    return out


def c_staged_left():
    try:
        return [x for x in os.listdir(CSTAGED) if x.endswith(".sh")]
    except FileNotFoundError:
        return []


def b_unsubmitted():
    if not os.path.isfile(os.path.join(BWATCH, "watch_submit.py")):
        return 0
    t, v = _EX["bcache"]
    if time.time() - t < 300:
        return v
    code = ("import sys; sys.path.insert(0, %r); import watch_submit as W; "
            "print(sum(1 for j in W.JOBS if not (W.MARK / j[0]).exists()))" % BWATCH)
    try:
        r = subprocess.run([BPY, "-I", "-c", code], capture_output=True, text=True, timeout=120, cwd="/tmp")
        v = int(r.stdout.strip().splitlines()[-1])
    except Exception:
        v = -1
    _EX["bcache"] = (time.time(), v)
    return v


def job_exit_check(st, conf):
    """returns an exit reason or None.  Own-idle = no own running task and no ready pending task."""
    tnow = time.time()
    ready = ready_pending(conf)
    if st or ready:
        _EX["idle_since"] = None
        _EX["dead_since"] = None
        if st and not ready and len(st) <= 2 and not other_batch_alive(conf) and not _EX["tail_logged"]:
            busy = {i.get("card") for i in st.values()}
            if len([c for c in cards() if c not in busy]) >= 2:
                log("LONG_TAIL advisory: only %s running here, %d cards idle, nothing ready in pending; consider moving"
                    " future long tasks to a 1-2 GPU job (PR_ONLY_REGEX runner, see report_A)" % (sorted(st), len(cards()) - len(busy)))
                _EX["tail_logged"] = True
        return None
    _EX["tail_logged"] = False
    if _EX["idle_since"] is None:
        _EX["idle_since"] = tnow
        log("own-idle: no running task here and no ready pending task; exit check starts")
    if tnow - _EX["idle_since"] < conf["EXIT_IDLE_MIN"] * 60:
        return None
    import glob as _gh
    if _gh.glob(os.path.join(Q, "HOLD*")):
        if not _EX.get("hold_logged"):
            log("HOLD present -> idle-exit rules suspended")
            _EX["hold_logged"] = True
        gp0 = [x for x in os.listdir(P) if x.endswith(".sh")]
        gr0 = [x for x in os.listdir(R) if x.endswith(".sh")]
        if gp0 and not gr0:
            if _EX.get("stall_since") is None:
                _EX["stall_since"] = tnow
            if tnow - _EX["stall_since"] >= conf["EXIT_IDLE_MIN"] * 60 and not _EX.get("stall_logged"):
                log(f"STALL_WARNING (HOLD present): nothing running anywhere, {len(gp0)} pending task(s) not ready: {sorted(gp0)[:20]}")
                with open(os.path.join(Q, "STALL_WARNING.txt"), "a") as _f:
                    _f.write(f"{now()}\t{NODE}\tpending_not_ready={len(gp0)}\t{sorted(gp0)}\n")
                _EX["stall_logged"] = True
        else:
            _EX["stall_since"] = None
            _EX["stall_logged"] = False
        return None
    _EX["hold_logged"] = False
    if other_batch_alive(conf):
        return f"idle {conf['EXIT_IDLE_MIN']:.0f} min and another batch runner is alive"
    gp = [x for x in os.listdir(P) if x.endswith(".sh")]
    gr = [x for x in os.listdir(R) if x.endswith(".sh")]
    cs = c_staged_left()
    bu = b_unsubmitted()
    if not gp and not gr and not cs and bu == 0:
        return "last batch runner: global pending, running (all nodes), C staged and B watcher are all empty"
    if not gr:
        if _EX["dead_since"] is None:
            _EX["dead_since"] = tnow
        if tnow - _EX["dead_since"] >= conf["EXIT_IDLE_MIN"] * 60:
            log(f"DEADLOCK: nothing running on any node for {conf['EXIT_IDLE_MIN']:.0f} min; stuck pending tasks "
                f"(dependencies never satisfied): {gp}; C staged left: {cs}; B watcher unsubmitted: {bu}")
            return "deadlock (stuck tasks listed above)"
    else:
        _EX["dead_since"] = None
    return None


def main():
    for d in (P, R, D, F, S, LOGS):
        os.makedirs(d, exist_ok=True)
    my_mtime = os.path.getmtime(SELF)
    idle_since = float(os.environ.get("PR_IDLE_SINCE", time.time()))
    log(f"runner up pid={os.getpid()} node={NODE} mode={MODE} cards={cards()} conf={read_conf()}")
    if MODE == "interactive":
        def _bye(signum, _frm):
            st0 = load_running()
            log(f"signal {signum}: re-queue {len(st0)} running task(s) and exit")
            for n, i in st0.items():
                requeue(n, i, f"runner exit on signal {signum}")
            sys.exit(0)

        for sg in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            signal.signal(sg, _bye)
    while True:
        conf = read_conf()
        reap()
        st = load_running()
        check_running(st)
        if MODE == "interactive":
            guard(st, conf)
            temp_log(conf)
        stop = os.path.exists(os.path.join(Q, "STOP"))
        if not stop:
            schedule(st, conf)
        pend = [x for x in os.listdir(P) if x.endswith(".sh")]
        if st or pend:
            idle_since = time.time()
        if stop and not st:
            log("STOP present and nothing running -> exit")
            return 0
        if MODE == "job":
            heartbeat(st)
            why = job_exit_check(st, conf)
            if why:
                log(f"EXIT: {why}")
                try:
                    os.remove(ALIVE)
                except FileNotFoundError:
                    pass
                return 0
        elif time.time() - idle_since > conf["IDLE_EXIT_H"] * 3600:
            log(f"idle > {conf['IDLE_EXIT_H']}h -> exit")
            return 0
        try:
            m = os.path.getmtime(SELF)
        except OSError:
            m = my_mtime
        if m != my_mtime:
            try:
                compile(open(SELF).read(), SELF, "exec")
                log("runner.py changed -> execv (running tasks kept)")
                os.environ["PR_IDLE_SINCE"] = str(idle_since)
                os.execv(sys.executable, [sys.executable, SELF] + sys.argv[1:])
            except SyntaxError as e:
                log(f"runner.py changed but has SyntaxError, keep old: {e}")
                my_mtime = m
        time.sleep(conf["SCAN_SEC"])


if __name__ == "__main__":
    sys.exit(main())
