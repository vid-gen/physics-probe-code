"""VDA-B native depth: data layer (Bonn RGB-D dynamic / TUM fr3 dynamic).

Sequence variants:
  bonn_lit  : 5 Bonn sequences, DepthCrafter/VDA literature crop = RGB frames 30..139 (110 frames) in the DepthCrafter
              sort order (dc_sort); the crop is the whole input video.
  bonn_full : all RGB frames of the 5 Bonn sequences (dc_sort order; agreement with timestamp order is audited).
  tum_full  : all RGB frames of 4 TUM fr3 dynamic sequences (rgb.txt timestamp order).
RGB-depth association: nearest timestamp, |dt| <= 20 ms; TUM one-to-one (greedy, as TUM associate.py), Bonn nearest depth
  per RGB frame (adjacent RGB frames may share one depth map); frames without association have no GT
  (still fed as video input, not scored). Bonn crowd3 is therefore paired by timestamp (index pairing in the original
  DepthCrafter script is off by about 90-180 ms).
Valid-pixel mask: GT in (0.001, 10] m (depth png / 5000, png==0 invalid).
Poses: groundtruth.txt pose nearest to the RGB timestamp (<=20 ms); Bonn uses T_ROS^-1 * P * T_ROS * T_m as documented by
  the dataset; TUM as given.
Intrinsics: TUM fr3 (535.4, 539.2, 320.1, 247.6); Bonn (542.822841, 542.576870, 315.593520, 237.756098); 640x480."""
from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np

DATA_ROOT = Path(os.environ.get('DATA_ROOT', '.'))
OUT = Path(os.environ.get('VN_OUT', str(Path(os.environ.get('OUTPUT_ROOT', '.')) / 'vda_native_out')))
BONN_DIR = DATA_ROOT / 'depth/bonn/extracted'
TUM_DIR = DATA_ROOT / 'depth/tum/extracted'
BONN_SEQS = ('balloon2', 'crowd2', 'crowd3', 'person_tracking', 'synchronous')
TUM_SEQS = ('sitting_xyz', 'walking_halfsphere', 'walking_static', 'walking_xyz')
VARIANTS = ('bonn_lit', 'bonn_full', 'tum_full')
LIT_START, LIT_END = 30, 140
ASSOC_TOL = 0.02
POSE_TOL = 0.02
DEPTH_SCALE = 5000.0
VALID_MIN, VALID_MAX = 1e-3, 10.0
INTR = {'tum': (535.4, 539.2, 320.1, 247.6), 'bonn': (542.822841, 542.576870, 315.593520, 237.756098)}
BONN_TM = np.array([[1.0157, 0.1828, -0.2389, 0.0113], [0.0009, -0.8431, -0.6413, -0.0098],
                    [-0.3009, 0.6147, -0.8085, 0.0111], [0, 0, 0, 1.0]])
BONN_TROS = np.array([[-1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])


def seqs_of(variant):
    return BONN_SEQS if variant.startswith('bonn') else TUM_SEQS


def seq_dir(variant, seq):
    return BONN_DIR / f'rgbd_bonn_{seq}' if variant.startswith('bonn') else TUM_DIR / f'rgbd_dataset_freiburg3_{seq}'


def dc_sort(names):
    names = sorted(names)
    return sorted(names, key=lambda x: int(x.split('.')[0][-4:]))


def read_list(p):
    out = []
    for line in open(p):
        if line.startswith('#') or not line.strip():
            continue
        t, f = line.split()[:2]
        out.append((float(t), f))
    return out


def associate(rgb_t, dep_t, tol=ASSOC_TOL, one_to_one=True):
    """Nearest-timestamp association, |dt| <= tol. one_to_one=True: greedy one-to-one as TUM associate.py (TUM);
    False: nearest depth per RGB frame, sharing allowed (Bonn).
    Returns j[i] (-1 if unassociated) and dt[i] (seconds, rgb - depth; for unassociated frames the nearest difference)."""
    rgb_t = np.asarray(rgb_t, float); dep_t = np.asarray(dep_t, float)
    cand = []
    near = np.empty(len(rgb_t), int)
    for i, t in enumerate(rgb_t):
        j = int(np.argmin(np.abs(dep_t - t))); near[i] = j
        if abs(dep_t[j] - t) <= tol:
            cand.append((abs(dep_t[j] - t), i, j))
    used_r, used_d = set(), set()
    J = -np.ones(len(rgb_t), int)
    if not one_to_one:
        for _, i, j in cand:
            J[i] = j
        cand = []
    for _, i, j in sorted(cand):
        if i in used_r or j in used_d:
            continue
        used_r.add(i); used_d.add(j); J[i] = j
    dt = np.where(J >= 0, rgb_t - dep_t[np.maximum(J, 0)], rgb_t - dep_t[near])
    return J, dt


def quat_to_T(t, q):
    x, y, z, w = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
    return T


def poses(variant, seq, rgb_t):
    a = np.loadtxt(seq_dir(variant, seq) / 'groundtruth.txt', comments='#')
    o = np.argsort(a[:, 0]); a = a[o]
    ts = a[:, 0]
    n = len(rgb_t)
    T = np.tile(np.eye(4), (n, 1, 1)); ok = np.zeros(n, bool); dt = np.full(n, np.nan)
    for i, t in enumerate(rgb_t):
        k = int(np.searchsorted(ts, t))
        best = min([j for j in (k - 1, k) if 0 <= j < len(ts)], key=lambda j: abs(ts[j] - t))
        dt[i] = ts[best] - t
        if abs(ts[best] - t) <= POSE_TOL:
            P = quat_to_T(a[best, 1:4], a[best, 4:8])
            T[i] = np.linalg.inv(BONN_TROS) @ P @ BONN_TROS @ BONN_TM if variant.startswith('bonn') else P
            ok[i] = True
    return T, ok, dt


def build_spec(variant, seq):
    """Returns dict: rgb_paths, rgb_t, depth_paths ('' if no GT), dep_dt_ms, has_assoc, src_idx (index in the full RGB
    sequence), T_wc, pose_ok, pose_dt_ms, K (3,3), plus audit information."""
    d = seq_dir(variant, seq)
    if variant.startswith('bonn'):
        rgb = dc_sort([x for x in os.listdir(d / 'rgb') if x.endswith('.png')])
        dep = dc_sort([x for x in os.listdir(d / 'depth') if x.endswith('.png')])
        rgb_t = np.array([float(x[:-4]) for x in rgb]); dep_t = np.array([float(x[:-4]) for x in dep])
        rgb_paths = [str(d / 'rgb' / x) for x in rgb]; dep_paths = [str(d / 'depth' / x) for x in dep]
        ts_sorted = bool(np.all(np.diff(rgb_t) > 0))
        intr = INTR['bonn']
    else:
        rl = read_list(d / 'rgb.txt'); dl = read_list(d / 'depth.txt')
        rgb_t = np.array([t for t, _ in rl]); dep_t = np.array([t for t, _ in dl])
        rgb_paths = [str(d / f) for _, f in rl]; dep_paths = [str(d / f) for _, f in dl]
        ts_sorted = bool(np.all(np.diff(rgb_t) > 0))
        intr = INTR['tum']
    J, dt = associate(rgb_t, dep_t, one_to_one=not variant.startswith('bonn'))
    idx = np.arange(len(rgb_paths))
    if variant == 'bonn_lit':
        idx = idx[LIT_START:LIT_END]
    T, ok, pdt = poses(variant, seq, rgb_t[idx])
    fx, fy, cx, cy = intr
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    idx_pair = [dep_paths[i] if i < len(dep_paths) else '' for i in idx]
    return dict(variant=variant, seq=seq, n=len(idx), src_idx=idx.tolist(),
                rgb_paths=[rgb_paths[i] for i in idx], rgb_t=rgb_t[idx],
                depth_paths=[dep_paths[J[i]] if J[i] >= 0 else '' for i in idx],
                dep_dt_ms=dt[idx] * 1000.0, has_assoc=(J[idx] >= 0),
                T_wc=T, pose_ok=ok, pose_dt_ms=pdt * 1000.0, K=K,
                rgb_ts_sorted=ts_sorted, n_rgb_total=len(rgb_paths), n_depth_total=len(dep_paths),
                depth_paths_index_pairing=idx_pair)


def load_rgb(paths, threads=4):
    import cv2
    from concurrent.futures import ThreadPoolExecutor
    cv2.setNumThreads(1)

    def rd(p):
        im = cv2.imread(p, cv2.IMREAD_COLOR)
        assert im is not None, p
        return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    with ThreadPoolExecutor(threads) as ex:
        return np.stack(list(ex.map(rd, paths)))


def load_gt(paths, shape, threads=4):
    """'' in paths = no GT (all zeros). Returns depth (N,H,W) float32 metres (invalid = 0) and valid (N,H,W) bool."""
    import cv2
    from concurrent.futures import ThreadPoolExecutor
    cv2.setNumThreads(1)
    H, W = shape

    def rd(p):
        if not p:
            return np.zeros((H, W), np.float32)
        d = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        assert d is not None and d.shape == (H, W), (p, None if d is None else d.shape)
        dm = d.astype(np.float64) / DEPTH_SCALE
        bad = (d == 0) | (dm <= VALID_MIN) | (dm > VALID_MAX)
        dm[bad] = 0
        return dm.astype(np.float32)
    with ThreadPoolExecutor(threads) as ex:
        g = np.stack(list(ex.map(rd, paths)))
    return g, g > 0


def write_assoc_csv(spec, path):
    """Frame index and association table."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.{os.getpid()}.{os.uname().nodename}.tmp')
    with open(tmp, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['eval_idx', 'src_rgb_idx', 'rgb_path', 'rgb_ts', 'depth_path', 'dt_ms', 'has_gt_assoc',
                    'pose_ok', 'pose_dt_ms', 'depth_path_index_pairing'])
        for i in range(spec['n']):
            w.writerow([i, spec['src_idx'][i], spec['rgb_paths'][i], f"{spec['rgb_t'][i]:.6f}", spec['depth_paths'][i],
                        f"{spec['dep_dt_ms'][i]:.3f}", int(spec['has_assoc'][i]), int(spec['pose_ok'][i]),
                        f"{spec['pose_dt_ms'][i]:.3f}", spec['depth_paths_index_pairing'][i]])
    os.replace(tmp, path)


def seq_out(variant, seq):
    return OUT / variant / seq
