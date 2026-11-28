"""(Original non-English docstring omitted in the public release.)"""
from __future__ import annotations

import dataclasses
import hashlib
import os
import sys
from pathlib import Path

os.environ.setdefault("MASS_PROBE_ROOT", (os.environ.get('DATA_ROOT', '<DATA_ROOT>') + ""))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
_REPO = Path((os.environ.get('OUTPUT_ROOT', '<OUTPUT_ROOT>') + "/first_round"))
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

import numpy as np
import torch

from mass_probe.genesis import data as D
from mass_probe.genesis import pool as P

_HERE = Path(__file__).resolve().parent
POOLS = ("target", "global", "delta")
MODES = ("ordered", "static", "terminal", "shuffle", "reverse")
EXECUTOR = "imgenc"

ORDER = ["dinov3_vits16", "dinov3_vitb16", "dinov2_vitl14", "mae_vitl16", "siglip2_base_512", "siglip2_so400m_512",
         "siglip2_so400m_naflex", "sam_vith", "sam3", "moge2_vitl", "vggt_1b", "dinov3_vitl16", "dinov3_vith16plus",
         "qwen25vl_7b_vision", "dinov3_vit7b16"]

GEOM = {
    "dinov3_vits16": dict(side=384),
    "dinov3_vitb16": dict(side=384),
    "dinov3_vitl16": dict(side=384),
    "dinov3_vith16plus": dict(side=384),
    "dinov3_vit7b16": dict(side=384),
    "mae_vitl16": dict(side=384),
    "dinov2_vitl14": dict(side=378),
    "moge2_vitl": dict(side=378, spec_override=dict(input_side=378, material_side=None)),
    "qwen25vl_7b_vision": dict(side=392, spec_override=dict(input_side=392, material_side=None)),
    "siglip2_so400m_naflex": dict(side=384, spec_override=dict(input_side=384, material_side=None),
                                  extra_override=dict(max_num_patches=576)),
    "siglip2_base_512": dict(side=512),
    "siglip2_so400m_512": dict(side=512),
    "sam_vith": dict(side=1024),
    "sam3": dict(side=1008),
    "vggt_1b": dict(side=518),
}


def row_name(model: str) -> str:
    return f"{model}_frame"


def get_spec(model: str):
    from mass_probe.v2_fair import registry

    spec = registry.get_spec(model)
    g = GEOM[model]
    kw = dict(g.get("spec_override", {}))
    if "extra_override" in g:
        ex = dict(spec.extra)
        ex.update(g["extra_override"])
        kw["extra"] = ex
    if kw:
        spec = dataclasses.replace(spec, **kw)
    return spec


def build(model: str, device: str = "cuda:0"):
    from mass_probe.v2_fair import registry

    spec = get_spec(model)
    ext = registry.module_of(model).build(spec, device)
    return spec, ext



def frames_to_input(rgb_u8: np.ndarray, idx, spec) -> torch.Tensor:
    """(Original non-English docstring omitted in the public release.)"""
    from mass_probe.v2_fair.common import get_resizer

    side = GEOM[spec.name]["side"]
    rs = get_resizer(spec.resize)
    return torch.stack([rs(np.ascontiguousarray(rgb_u8[int(i)]), side) for i in idx])


def _overlap_matrix(n_src: int, n_tok: int) -> np.ndarray:
    """(Original non-English docstring omitted in the public release.)"""
    edges = np.arange(n_tok + 1, dtype=np.float64) * n_src / n_tok
    lo = np.maximum(edges[:-1, None], np.arange(n_src)[None, :])
    hi = np.minimum(edges[1:, None], np.arange(n_src)[None, :] + 1)
    return np.clip(hi - lo, 0, None) / (n_src / n_tok)


_OV: dict = {}


def area_weights(m: torch.Tensor, grid_hw) -> torch.Tensor:
    """(Original non-English docstring omitted in the public release.)"""
    T, S1, S2 = m.shape
    gh, gw = grid_hw
    key = (S1, S2, gh, gw)
    if key not in _OV:
        _OV[key] = (torch.from_numpy(_overlap_matrix(S1, gh)), torch.from_numpy(_overlap_matrix(S2, gw)))
    ah, aw = _OV[key]
    w = torch.einsum("hi,tij,wj->thw", ah, m.double().cpu(), aw)
    return w.float()



@torch.no_grad()
def encode_unique(ext, spec, x_unique: torch.Tensor):
    """(Original non-English docstring omitted in the public release.)"""
    out = {p: [] for p in spec.positions}
    with torch.inference_mode():
        for i in range(x_unique.shape[0]):
            f = ext.extract(x_unique[i:i + 1].to(ext.device if hasattr(ext, "device") else "cuda:0", torch.float32))
            for p in spec.positions:
                out[p].append(f[p].float())
    return {p: torch.cat(v, 0) for p, v in out.items()}


def _inv(uniq: np.ndarray, idx: np.ndarray) -> np.ndarray:
    pos = np.searchsorted(uniq, idx)
    assert np.array_equal(uniq[pos], idx)
    return pos


@torch.no_grad()
def episode_features(ext, spec, rgb: np.ndarray, mask: np.ndarray, modes=MODES, info: dict | None = None):
    """(Original non-English docstring omitted in the public release.)"""
    c = len(rgb)
    idx = {mo: D.frame_indices(c, mo, "sampled") for mo in MODES}
    uniq = np.unique(idx["ordered"])
    for mo in MODES:
        assert np.isin(idx[mo], uniq).all(), mo
    for mo in ("shuffle", "reverse"):
        assert np.array_equal(np.sort(idx[mo]), np.sort(idx["ordered"])), mo
    x = frames_to_input(rgb, uniq, spec)
    _, m_u = D.prepare(rgb, mask, uniq, D.SIZE)
    maps = encode_unique(ext, spec, x)
    dmax = max(int(v.shape[-1]) for v in maps.values())
    res = {f"{mo}_{q}": [] for mo in modes for q in POOLS}
    if info is not None:
        info.update(n_unique=int(len(uniq)), grids={}, dims={}, sum_w_min_frame={}, sum_w_total_ordered={},
                    perm_target_maxdiff={}, perm_global_maxdiff={})
    for p in spec.positions:
        z_u = maps[p]
        gh, gw, C = (int(s) for s in z_u.shape[1:])
        w_u = area_weights(m_u, (gh, gw))
        assert (w_u.reshape(len(uniq), -1).sum(1) > 0).all(), "某帧 Σw=0"
        r = {}
        for mo in modes:
            inv = torch.as_tensor(_inv(uniq, idx[mo]), device=z_u.device)
            r[mo] = P.pool_framewise(z_u[inv], w_u[inv.cpu()])
        for mo in ("shuffle", "reverse"):
            if mo in modes and "ordered" in r:
                if info is not None:
                    info["perm_target_maxdiff"].setdefault(mo, {})[p] = float(np.abs(r[mo]["target"] - r["ordered"]["target"]).max())
                    info["perm_global_maxdiff"].setdefault(mo, {})[p] = float(np.abs(r[mo]["global"] - r["ordered"]["global"]).max())
                r[mo]["target"], r[mo]["global"] = r["ordered"]["target"].copy(), r["ordered"]["global"].copy()
        for mo in modes:
            for q in POOLS:
                v = np.zeros(dmax, dtype=np.float32)
                v[:C] = r[mo][q]
                res[f"{mo}_{q}"].append(v)
        if info is not None:
            info["grids"][p], info["dims"][p] = [gh, gw], C
            info["sum_w_min_frame"][p] = float(w_u.reshape(len(uniq), -1).sum(1).min())
            info["sum_w_total_ordered"][p] = float(w_u[_inv(uniq, idx["ordered"])].sum())
    out = {k: np.stack(v) for k, v in res.items()}
    for mo in modes:
        out[f"{mo}_source_indices"] = idx[mo]
    if info is not None:
        info["d_pad"] = dmax
        info["_maps"] = maps
        info["_x"], info["_m"], info["_uniq"] = x, m_u, uniq
    return out


def file_sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def code_sha() -> dict:
    return {"ei2_core.py": file_sha(_HERE / "ei2_core.py")}


def protocol(model: str, spec, ext, group: str, modes, weights: dict) -> dict:
    g = GEOM[model]
    return dict(
        model=row_name(model), registry_model=model, executor=EXECUTOR, group=group,
        plan="genesis_plan v1.1 §8.1 B2（协议同 §2.6 sd21_frame），无 σ", modes=list(modes),
        layout="sampled32（每帧独立 batch=1 前向；唯一帧前向一次，5 个 mode 由同一组逐帧特征组合）",
        input_side=g["side"], resize=spec.resize_name(), spec_override=g.get("spec_override", {}),
        extra_override=g.get("extra_override", {}), positions=list(spec.positions), precision=spec.precision,
        weights=weights, mask_weights="精确面积重叠平均到 token 网格（384 掩码，不二值化）",
        pooling="mass_probe.genesis.pool.pool_framewise；shuffle/reverse 的 target/global 复用 ordered（恒等），delta 真实计算；补零到最大维度",
        code_sha=code_sha(),
    )
