"""an earlier pipeline stage (T5 = reverse_view_and_material_controls): loader for the reverse / new-camera Genesis features of this round.
Drop-in replacement of the night round's temporal_controls/readout/pfeat.py for genesis_tc.py (same rows() / load() signatures):
the `mode` argument of load() is the CONDITION of this round:
   anchor_normal : original camera, frames in normal order (re-extracted this round; anchor 1)
   reverse       : original camera, input window reversed (32-frame models 31..0; LTX-2.5 / Cosmos 32..0)
   yaw35, elev15 : new camera (genesis_extension_pack/01_data/01_new_viewpoints/<view>), normal order
   ordered       : alias of anchor_normal (used by verify code paths)
Rows / labels / splits = pfeat.rows(task, win) of the night round (labels_genesis_w32.csv for the 32-frame models, manifest
labels = w33 for LTX-2.5 / Cosmos). New-camera files carry the camera video sha (checked here against samples.json).
Feature layout (T5/features/genesis_rv/<view>/...):
   frame (dinov3_vitl16, vggt_1b): perframe/<model>_frame/<id>.npz target (33,L,D) fp32 -> mean over the condition's frames
   venc  (vjepa21_vitl, qwen3vl_8b_vis): w32/venc/<model>/main/<id>.npz keys ordered_target / reverse_target
   store (ltx25_22b, cosmos25_2b): w33/store/<model>/<e0|rv>/<id>.npz (e0 = ordered, rv = reverse), sigma* of the task
"""
from __future__ import annotations

import os
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.environ.get('DATA_ROOT', '.'), 'temporal_and_shape_controls/temporal_controls/readout'))
import pfeat as PF

ROOT = PF.ROOT
T4 = PF.T4
T5 = ROOT / 'reverse_view_and_material_controls'
FE = T5 / 'features/genesis_rv'
SUP = ROOT / 'genesis_extension_pack'
D = PF.D
KIND, WINDOW, NBLOCKS, NAME, SIGSTAR, CAND = PF.KIND, PF.WINDOW, PF.NBLOCKS, PF.NAME, PF.SIGSTAR, PF.CAND
COND = {'anchor_normal': ('orig', 'ordered'), 'ordered': ('orig', 'ordered'), 'reverse': ('orig', 'reverse'),
        'yaw35': ('yaw35', 'ordered'), 'elev15': ('elev15', 'ordered')}
MODES = tuple(COND)


@lru_cache(maxsize=None)
def cam_sha(view):
    out = {}
    for r in json.loads((SUP / '02_labels_and_splits/camera/samples.json').read_text(encoding='utf-8-sig')):
        if r['view'] == view:
            out[r['source_episode_id']] = r['video_ref']['sha256']
    return out


def rows(task, win):
    return PF.rows(task, win)


def prefix(row, win):
    return PF.prefix(row, win)


def frame_indices(model, win, cond, row):
    """source frame indices actually fed / averaged for this condition (relative to the video)."""
    view, mode = COND[cond]
    c = prefix(row, win)
    if KIND[model] == 'store':
        return D.native_indices(c, mode)
    return D.source_indices(c, mode, 32)


def _path(model, win, cond, row):
    view, mode = COND[cond]
    kind = KIND[model]
    if kind == 'frame':
        return FE / view / 'perframe' / f'{model}_frame' / f"{row['episode_id']}.npz"
    if kind == 'venc':
        return FE / view / 'w32/venc' / model / 'main' / f"{row['episode_id']}.npz"
    return FE / view / 'w33/store' / model / ('rv' if mode == 'reverse' else 'e0') / f"{row['episode_id']}.npz"


def load(model, win, cond, rs, positions=None, dtype=np.float64):
    assert cond in COND, cond
    view, mode = COND[cond]
    kind = KIND[model]
    assert win == WINDOW[model], (model, win)
    vals, axis = [], None
    for r in rs:
        sha = r['video_sha'] if view == 'orig' else cam_sha(view)[r['episode_id']]
        with np.load(_path(model, win, cond, r), allow_pickle=False) as d:
            if kind == 'frame':
                assert str(d['episode_id']) == r['episode_id']
                a = [str(s) for s in d['axis']]
                idx = D.source_indices(prefix(r, win), mode, 32)
                assert idx.max() < d['target'].shape[0]
                v = d['target'][idx].astype(np.float64).mean(0)
            elif kind == 'venc':
                assert str(d['sample_id']) == r['episode_id']
                assert int(d['prefix_frames']) == prefix(r, win), (r['episode_id'], int(d['prefix_frames']))
                a = [str(s) for s in d['layer_names']]
                v = d[f'{mode}_target']
            else:
                assert str(d['episode_id']) == r['episode_id']
                assert int(d['prefix_frames']) == prefix(r, win)
                assert np.array_equal(d[f'{mode}_source_indices'], D.native_indices(prefix(r, win), mode))
                a = [str(s) for s in d['feature_axis']]
                v = d[f'{mode}_target']
        if axis is None:
            axis = a
        assert a == axis
        vals.append(np.asarray(v, dtype=dtype))
    x = np.stack(vals)
    assert np.isfinite(x).all()
    if kind == 'store':
        sig = {SIGSTAR[model][r['task']] for r in rs}
        assert len(sig) == 1
        sig = sig.pop()
        keep = [i for i, n in enumerate(axis) if n.split('/', 1)[0] == sig]
        x, axis = x[:, keep], [axis[i] for i in keep]
    if positions is not None:
        keep = [axis.index(p) if p in axis else [n.split('/', 1)[-1] for n in axis].index(p) for p in positions]
        x, axis = x[:, keep], [axis[i] for i in keep]
    return x, axis


def count(model, cond, task):
    win = WINDOW[model]
    rs = rows(task, win)
    return sum(_path(model, win, cond, r).exists() for r in rs), len(rs)
