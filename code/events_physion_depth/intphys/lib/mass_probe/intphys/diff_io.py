"""IntPhys image diffusion features, retaining each of the 32 sampled frames.

Only the build functions of the existing Genesis cores are imported.  Each
forward keeps their fixed frame chunk and internal B*K noise batch unchanged;
its fp32 K-averaged maps are pooled immediately, then stored as fp16 on CPU.
Protocol metadata can be obtained without importing torch or loading models.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

FRAME_INDICES = list(range(0, 64, 2))
SIGMA_KEYS = ("t0", "t255", "t671")
SIGMAS = (0.0, 0.255, 0.671)
POOL_VERSION = "frame_spatial_mean_grid4_nonoverlap_floor_v1"
_SD_LAYERS = ("down3", "mid", "up0", "up1", "up2", "up3")
_XL_LAYERS = ("L4", "L8", "L14", "L21", "L28")
ROWS = {
    "sd21_frame": {"model": "sd21_unet", "chunk": 16, "d_pad": 1280,
                   "layers": _SD_LAYERS, "env": "diffusion_encoder"},
    "sd15_unet_frame": {"model": "sd15_unet", "chunk": 16, "d_pad": 1280,
                        "layers": _SD_LAYERS, "env": "v2f_diffusion"},
    "dit_xl2_frame": {"model": "dit_xl2", "chunk": 16, "d_pad": 1152,
                      "layers": _XL_LAYERS, "env": "v2f_diffusion"},
    "sit_xl2_frame": {"model": "sit_xl2", "chunk": 16, "d_pad": 1152,
                      "layers": _XL_LAYERS, "env": "v2f_diffusion"},
    "sit_xl2_repa_frame": {"model": "sit_xl2_repa", "chunk": 16, "d_pad": 1152,
                           "layers": _XL_LAYERS, "env": "v2f_diffusion"},
    "sd35_medium_frame": {"model": "sd35_medium", "chunk": 8, "d_pad": 1536,
                          "layers": ("L6", "L9", "L12", "L15", "L18", "L24"),
                          "env": "v2f_diffusion"},
}
_REPO = Path(os.environ.get("PROBE_REPO", str(Path(__file__).resolve().parents[3])))
_CORES: dict[str, Any] = {}


def _genesis_core(sd21: bool):
    """Load a core by file path since Genesis's earlier Genesis extractor/earlier Genesis extractor are not packages."""
    name = "_intphys_genesis_sd21_core" if sd21 else "_intphys_genesis_ed_core"
    if name not in _CORES:
        relative = ("E-C/genesis_sd21_core.py" if sd21 else "E-D/ed_core.py")
        spec = importlib.util.spec_from_file_location(name, _REPO / "scripts/genesis" / relative)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot import Genesis core {relative}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _CORES[name] = module
    return _CORES[name]


def build_extractor(row: str, device: str = "cuda:0"):
    """Reuse Genesis builds, including its DiT 384-to-256-checkpoint override."""
    cfg = ROWS[row]
    core = _genesis_core(row == "sd21_frame")
    ext = core.build_sd21(device=device) if row == "sd21_frame" else core.build(row, device=device)
    if tuple(ext.positions) != tuple(cfg["layers"]):
        raise RuntimeError(f"{row}: extractor positions {ext.positions} differ from {cfg['layers']}")
    if tuple(ext.noise_seeds) != (1000, 1001, 1002, 1003) or not ext.internal_k_average:
        raise RuntimeError(f"{row}: extractor does not follow Genesis internal K=4 noise averaging")
    return ext


def protocol(row: str) -> dict[str, Any]:
    """Return JSON-safe protocol and SHA1 prefix; this never constructs a model."""
    cfg = ROWS[row]
    layers = list(cfg["layers"])
    is_sd = cfg["model"] in ("sd15_unet", "sd21_unet")
    is_dit = cfg["model"] == "dit_xl2"
    valid_dims = dict(zip(layers, (1280, 1280, 1280, 1280, 640, 320))) if is_sd else {
        p: cfg["d_pad"] for p in layers
    }
    grids = dict(zip(layers, ([6, 6], [6, 6], [12, 12], [24, 24], [48, 48], [48, 48]))) if is_sd else {
        p: [24, 24] for p in layers
    }
    if is_sd or is_dit:
        network_t = (0, 99, 568) if is_sd else (0, 100, 400)
        convention = "DDPM integer t = argmin |sigma_eq(t)-sigma|; sigma=0 is noiseless t=0"
        schedule = {"kind": "scaled_linear" if is_sd else "linear",
                    "beta_start": 0.00085 if is_sd else 0.0001,
                    "beta_end": 0.012 if is_sd else 0.02, "num_train_timesteps": 1000}
        process = "sqrt(abar_t)*x0 + sqrt(1-abar_t)*epsilon; sigma=0 bypasses noise"
    else:
        schedule = None
        process = "(1-sigma)*x0 + sigma*epsilon"
        if row == "sit_xl2_frame":
            network_t, convention = (1.0, 0.745, 0.329), "SiT t_model=1-sigma (t=1 clean)"
        elif row == "sit_xl2_repa_frame":
            network_t, convention = SIGMAS, "REPA t_model=sigma (t=0 clean)"
        else:
            network_t, convention = (0.0, 255.0, 671.0), "SD3.5 timestep=1000*sigma; no scheduler shift"
    precision = "bf16_autocast"
    if row in ("sit_xl2_frame", "sit_xl2_repa_frame"):
        precision = os.environ.get("V2F_SIT_COMPUTE_PRECISION", "bf16_autocast").strip() or "bf16_autocast"
        if precision not in ("bf16_autocast", "fp32_tf32off"):
            raise ValueError(f"Unsupported V2F_SIT_COMPUTE_PRECISION={precision!r}")
    p: dict[str, Any] = {
        "protocol_version": "intphys_T05_frame_v1", "row": row, "model": cfg["model"],
        "env": cfg["env"], "layers": layers, "sigma_keys": list(SIGMA_KEYS), "sigmas": list(SIGMAS),
        "T_prime": 32, "frame_indices": list(FRAME_INDICES), "source_indices": list(FRAME_INDICES),
        "source_indices_kind": "indices into 65-frame cache; original-video indices supplied by driver",
        "resolution": [384, 384], "dtype": "float16", "d_pad": cfg["d_pad"],
        "valid_dims": valid_dims, "grids": grids, "chunk": cfg["chunk"],
        "batching": "contiguous sampled-cache frames; fixed Genesis chunk; sigma>0 forward batch B*4",
        "pool_version": POOL_VERSION,
        "pool_time": "per-frame unweighted spatial mean; time axis preserved",
        "pool_grid4": "row-major 4x4 nonoverlapping cells; bounds floor(i*H/4), floor(j*W/4); mean each cell",
        "grid4_6x6_bounds": [0, 1, 3, 4, 6], "token_aggregation_dtype": "float32",
        "padding": "zeros after spatial pooling up to d_pad; valid_dims gives unpadded channels",
        "compute_precision": precision, "sigma_to_network_t": dict(zip(SIGMA_KEYS, network_t)),
        "network_time_convention": convention, "sigma_to_key_t": dict(zip(SIGMA_KEYS, (0, 255, 671))),
        "ddpm_schedule": schedule,
        "noise": {"kind": "ddpm" if is_sd or is_dit else "flow", "forward_process": process,
                  "sigma_eq_definition": "flow SNR=((1-sigma)/sigma)^2; DDPM SNR=abar/(1-abar); sigma_eq=1/(1+sqrt(SNR))",
                  "seeds": [1000, 1001, 1002, 1003], "k_per_sigma": [1, 4, 4],
                  "seed_argument": None, "k_average": "fp32 token maps before spatial pooling; internal B*K forward",
                  "draw": "CPU torch.Generator.manual_seed(seed); randn((1,*latent_shape),dtype=float32)",
                  "sharing": "same latent shape shares each seeded noise across all frames and clips"},
        "position_embedding": ("DiT-XL-2-256 checkpoint; diffusers sin-cos recomputed at 24x24"
                               if is_dit else "SiT native16 sin-cos bicubic interpolation to24"
                               if row in ("sit_xl2_frame", "sit_xl2_repa_frame") else "Genesis unchanged"),
        "conditioning": ("null class 1000; no CFG" if is_dit or row.startswith("sit_") else
                         "empty CLIP-L/G prompt + T5 zeros; no CFG" if row == "sd35_medium_frame" else
                         "empty CLIP prompt; no CFG"),
    }
    payload = json.dumps(p, sort_keys=True, separators=(",", ":"), allow_nan=False)
    p["protocol_hash"] = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]
    return p


def _map_fp32(z):
    if z.ndim != 4 or any(int(v) <= 0 for v in z.shape):
        raise ValueError(f"Expected nonempty (T,H,W,C) maps, got {tuple(z.shape)}")
    if isinstance(z, np.ndarray):
        return z.astype(np.float32, copy=False)
    import torch
    if not isinstance(z, torch.Tensor):
        raise TypeError("Expected numpy array or torch tensor")
    return z.to(dtype=torch.float32)


def pool_time(z):
    """(T,H,W,C) -> fp32 (T,C), keeping time; torch/numpy input stays same type."""
    z = _map_fp32(z)
    return z.mean(axis=(1, 2)) if isinstance(z, np.ndarray) else z.mean(dim=(1, 2))


def pool_grid4(z):
    """(T,H,W,C) -> fp32 (T,16,C), row-major disjoint floor-boundary cells.

    For H=W=6 the boundaries are [0,1,3,4,6], giving 1/2/1/2
    tokens per axis.  No adaptive-pool overlapping bins are used.
    """
    z = _map_fp32(z)
    h, w = (int(v) for v in z.shape[1:3])
    if h < 4 or w < 4:
        raise ValueError(f"4x4 pooling requires H,W>=4, got {h}x{w}")
    cells = [pool_time(z[:, i*h//4:(i+1)*h//4, j*w//4:(j+1)*w//4, :])
             for i in range(4) for j in range(4)]
    if isinstance(z, np.ndarray):
        return np.stack(cells, axis=1)
    import torch
    return torch.stack(cells, dim=1)


def encode_clip(ext, row: str, rgb32: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Encode uint8 RGB (32,384,384,3), return CPU fp16 arrays and metadata.

    Duplicate source frames are deliberately retained: the driver provides only
    cache RGB, so pixel equality cannot identify original source-frame identity.
    Every clip has the same complete chunks and numerical batch shapes.
    """
    import torch

    cfg = ROWS[row]
    if not isinstance(rgb32, np.ndarray) or rgb32.dtype != np.uint8 or rgb32.shape != (32, 384, 384, 3):
        raise ValueError("rgb32 must be a numpy uint8 array with shape (32,384,384,3)")
    layers = tuple(cfg["layers"])
    if tuple(ext.positions) != layers:
        raise ValueError(f"{row}: layer mismatch: {ext.positions} != {layers}")
    d_pad = cfg["d_pad"]
    arrays = {"feat_global": np.zeros((len(layers), 3, 32, d_pad), dtype=np.float16),
              "feat_grid4": np.zeros((len(layers), 3, 32, 16, d_pad), dtype=np.float16)}
    info = protocol(row)
    info.update({"n_frames": 32, "n_unique": None, "dims": {}, "grids": {},
                 "n_chunks": 32 // cfg["chunk"], "n_extract_calls": 3 * (32 // cfg["chunk"])})
    with torch.no_grad():
        for start in range(0, 32, cfg["chunk"]):
            stop = min(start + cfg["chunk"], 32)
            x = torch.from_numpy(np.ascontiguousarray(rgb32[start:stop])).permute(0, 3, 1, 2)
            x = x.to(device=ext.device, dtype=torch.float32).div_(255.0)
            for si, sigma in enumerate(SIGMAS):
                maps = ext.extract(x, sigma=sigma, seed=None)
                for li, layer in enumerate(layers):
                    z = maps[layer]
                    if z.ndim != 4 or z.shape[0] != stop-start:
                        raise ValueError(f"{row}/{layer}: unexpected map shape {tuple(z.shape)}")
                    h, w, c = (int(v) for v in z.shape[1:])
                    if c > d_pad:
                        raise ValueError(f"{row}/{layer}: {c} channels exceed d_pad={d_pad}")
                    if layer in info["dims"] and (info["dims"][layer] != c or info["grids"][layer] != [h, w]):
                        raise ValueError(f"{row}/{layer}: map shape changed across chunks/sigmas")
                    info["dims"][layer], info["grids"][layer] = c, [h, w]
                    g, grid = pool_time(z), pool_grid4(z)
                    arrays["feat_global"][li, si, start:stop, :c] = g.cpu().numpy().astype(np.float16)
                    arrays["feat_grid4"][li, si, start:stop, :, :c] = grid.cpu().numpy().astype(np.float16)
                    del z, g, grid
                del maps
            del x
    if info["dims"] != info["valid_dims"]:
        raise ValueError(f"{row}: actual channel dimensions {info['dims']} differ from protocol {info['valid_dims']}")
    for key, value in arrays.items():
        if not np.isfinite(value).all():
            raise FloatingPointError(f"{row}: non-finite values in {key} after fp16 conversion")
    return arrays, info
