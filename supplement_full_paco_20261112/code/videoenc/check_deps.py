"""Check that task headers and dependencies parse, using the runner's own parse_header / snapshot / find_dep (import only, the runner is not started).
usage: python3 check_deps.py <dir with .sh>   (tasks in that directory are treated as already pending)"""
import importlib.util, os, sys
D = os.path.join(os.environ["SUPP_CODE"], "queue")
spec = importlib.util.spec_from_file_location("qrunner", f"{D}/runner.py"); R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
src = sys.argv[1]
names = sorted(R.stem(f) for f in os.listdir(src) if f.endswith(".sh"))
snap = R.snapshot(); snap["pending"] = sorted(set(snap["pending"]) | set(names))
bad = 0
for n in names:
    h = R.parse_header(os.path.join(src, n + ".sh"))
    st = {d: R.find_dep(d, snap) for d in h["after"]}
    ok = h["err"] is None and all(v != "missing" for v in st.values()) and os.access(os.path.join(src, n + ".sh"), os.X_OK)
    bad += not ok
    print(("OK  " if ok else "BAD ") + f"{n}: gpus={h['gpus']} where={h['where']} mem={h['mem']} after={st} err={h['err']}")
sys.exit(1 if bad else 0)
