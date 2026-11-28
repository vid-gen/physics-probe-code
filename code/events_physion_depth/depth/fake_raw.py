"""Unit-test helper: writes fake raw disparities derived from GT (2.5/GT+0.1, 5 m where GT is missing, optional noise /
per-frame scale drift) under VN_OUT, imitating the vn_infer products."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_data as D
variant, seq = sys.argv[1], sys.argv[2]
sp = D.build_spec(variant, seq)
g, v = D.load_gt(sp['depth_paths'], (480, 640))
base = 2.5 / np.where(v, g, 5.0) + 0.1
rng = np.random.default_rng(0)
od = D.seq_out(variant, seq) / 'raw'; od.mkdir(parents=True, exist_ok=True)
N = sp['n']
for s, drift in [('offline', 0.0), ('stream', 0.02), ('current', 0.05), ('stream_from32', 0.02)]:
    cov = np.arange(32, N) if s == 'stream_from32' else np.arange(N)
    f = (1 + drift * rng.standard_normal(len(cov)))[:, None, None]
    d = (base[cov] * f).astype(np.float32)
    np.save(od / f'{s}.npy', d.astype(np.float16))
    json.dump(dict(covered_eval_idx=cov.tolist(), perm=None, finite=True, n_negative=0, fp16_max_rel_err=0.0,
                   sec_per_frame=0.0, peak_vram_gb=0.0, min=float(d.min()), max=float(d.max()), mean=float(d.mean())),
              open(od / f'{s}.json', 'w'))
print('fake raw written', od)
