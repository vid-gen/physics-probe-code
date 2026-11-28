"""frame-extractor frozen frame/video encoders for the 65-frame IntPhys RGB cache.

Genesis modules are imported read-only. V-JEPA receives the first 64 *real*
frames with no placeholder or attention mask; image encoders receive cache
indices 0, 2, ..., 62, independently at batch size one. Only pooled maps are
retained, never all frames' token maps.
"""
from __future__ import annotations

import gc
import importlib.util
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
os.environ.setdefault("HF_HUB_OFFLINE", "1")
REPO = Path(os.environ.get("PROBE_REPO", str(Path(__file__).resolve().parents[3])))
VJEPA_ROWS = ("vjepa21_vitG", "vjepa2_vitg_384")
IMAGE_MODELS = (
    "dinov3_vits16", "dinov3_vitb16", "dinov2_vitl14", "mae_vitl16",
    "siglip2_base_512", "siglip2_so400m_512", "siglip2_so400m_naflex",
    "sam_vith", "sam3", "moge2_vitl", "vggt_1b", "dinov3_vitl16",
    "dinov3_vith16plus", "qwen25vl_7b_vision", "dinov3_vit7b16",
)
ROWS = VJEPA_ROWS + tuple(f"{name}_frame" for name in IMAGE_MODELS)
FIRST_BATCH = VJEPA_ROWS + (
    "dinov3_vitl16_frame", "siglip2_so400m_512_frame", "vggt_1b_frame",
)
POOL_VERSION = "spatial-fp32-mean_grid4-exact-area-rowmajor-v1"
POOLING_VERSION = POOL_VERSION
IMAGE_INDICES = tuple(range(0, 64, 2))
IMAGE_DIMS = {
    "dinov3_vits16": 384, "dinov3_vitb16": 768, "dinov3_vitl16": 1024,
    "dinov3_vith16plus": 1280, "dinov3_vit7b16": 4096,
    "dinov2_vitl14": 1024, "mae_vitl16": 1024,
    "siglip2_base_512": 768, "siglip2_so400m_512": 1152,
    "siglip2_so400m_naflex": 1152, "sam_vith": 1280, "sam3": 1024,
    "moge2_vitl": 1024, "vggt_1b": 2048, "qwen25vl_7b_vision": 1280,
}


@lru_cache(maxsize=2)
def _genesis_module(name: str):
    paths = {
        "vjepa": REPO / "scripts/genesis/E-J/vjepa_genesis.py",
        "ei2": REPO / "scripts/genesis/E-I2/ei2_core.py",
    }
    module_name = f"_intphys_T04_genesis_{name}"
    spec = importlib.util.spec_from_file_location(module_name, paths[name])
    if spec is None or spec.loader is None:
        raise ImportError(str(paths[name]))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _check_rgb(rgb: np.ndarray) -> None:
    if not isinstance(rgb, np.ndarray) or rgb.shape != (65, 384, 384, 3) or rgb.dtype != np.uint8:
        raise ValueError("expected numpy uint8 RGB cache (65,384,384,3)")


def pool_time(z: torch.Tensor) -> torch.Tensor:
    """THWD -> TD: preserve time, mean over spatial tokens in float32."""
    if z.ndim != 4 or min(z.shape) < 1:
        raise ValueError(f"expected nonempty THWD, got {tuple(z.shape)}")
    return z.float().mean(dim=(1, 2))


@lru_cache(maxsize=32)
def _area_matrix(n: int) -> torch.Tensor:
    """4 x n weights: exact overlap of unit tokens and equal-width cells.

    A token crossing a cell boundary contributes to both cells in proportion
    to overlap, rather than being duplicated at full weight (adaptive pooling).
    Edges/weights are constructed in fp64 and reduced with fp32 accumulation.
    """
    edges = np.arange(5, dtype=np.float64) * n / 4
    src = np.arange(n, dtype=np.float64)
    overlap = np.maximum(0, np.minimum(edges[1:, None], src[None] + 1)
                         - np.maximum(edges[:-1, None], src[None]))
    return torch.from_numpy((overlap / (n / 4)).astype(np.float32))


def pool_grid4(z: torch.Tensor) -> torch.Tensor:
    """THWD -> T,16,D: exact-area 4x4 spatial means in row-major order.

    This definition also covers 27x27 (DINOv2/MoGe), 37x37 (VGGT) and other
    grids not divisible by four. The mean of the 16 cells equals pool_time.
    """
    if z.ndim != 4 or min(z.shape) < 1:
        raise ValueError(f"expected nonempty THWD, got {tuple(z.shape)}")
    t, h, w, d = z.shape
    z = z.float()
    if h % 4 == 0 and w % 4 == 0:
        return z.reshape(t, 4, h // 4, 4, w // 4, d).mean((2, 4)).reshape(t, 16, d)
    ah = _area_matrix(h).to(z.device)
    aw = _area_matrix(w).to(z.device)
    with torch.autocast(device_type=z.device.type, enabled=False):
        reduced = torch.einsum("ah,thwd->tawd", ah, z)
        return torch.einsum("bw,tawd->tabd", aw, reduced).reshape(t, 16, d)


def _metadata(row, layers, dim, indices, side, **extra):
    return dict(model=row, layers=list(layers), sigmas=["t0"], T_prime=32,
                source_indices=list(indices), source_indices_domain="65-frame cache",
                resolution=[side, side], cache_resolution=[384, 384],
                pooling_version=POOL_VERSION, dim=int(dim), dtype="float16",
                adapter_version="T04-v1", **extra)


def _outputs(metadata):
    l, d = len(metadata["layers"]), metadata["dim"]
    return {
        "feat_global": np.zeros((l, 1, 32, d), dtype=np.float16),
        "feat_grid4": np.zeros((l, 1, 32, 16, d), dtype=np.float16),
    }


def _store_pooled(out, layer, z, frame=None):
    g = pool_time(z).cpu().numpy()
    c = pool_grid4(z).cpu().numpy()
    if not np.isfinite(g).all() or not np.isfinite(c).all():
        raise ValueError(f"nonfinite pooled features at layer {layer}")
    width = g.shape[-1]
    if width > out["feat_global"].shape[-1]:
        raise ValueError(f"layer {layer} width {width} exceeds metadata dim")
    if np.any(np.abs(g) > np.finfo(np.float16).max) or np.any(np.abs(c) > np.finfo(np.float16).max):
        raise ValueError(f"fp16 overflow at layer {layer}")
    if frame is None:
        out["feat_global"][layer, 0, :, :width] = g
        out["feat_grid4"][layer, 0, :, :, :width] = c
    else:
        out["feat_global"][layer, 0, frame, :width] = g[0]
        out["feat_grid4"][layer, 0, frame, :, :width] = c[0]


class VJEPAEncoder:
    def __init__(self, row: str, device: str):
        original = _genesis_module("vjepa")
        self.device = torch.device(device)
        self.base = original.VJEPAGenesisEncoder(row, dtype="bf16", device=device)
        self.metadata = _metadata(
            row, [f"blocks.{i}" for i in range(self.base.depth)], self.base.dim,
            range(64), 384, frames_per_forward=64, token_grid=[32, 24, 24],
            temporal_groups=[list(range(i, i + 2)) for i in range(0, 64, 2)],
            precision="bf16 weights + bf16 autocast", weights_sha256=self.base.spec["sha256"],
            hook="block residual stream before final norm", attention_mask=None,
        )

    @torch.inference_mode()
    def encode(self, rgb: np.ndarray) -> dict[str, np.ndarray]:
        _check_rgb(rgb)
        out = _outputs(self.metadata)
        x01 = torch.from_numpy(np.array(rgb[:64], copy=True)).permute(0, 3, 1, 2).float().div_(255)
        x = self.base.normalize(x01)
        del x01
        count = [0]

        def make_hook(index):
            def hook(_module, _inputs, output):
                z = output[0] if isinstance(output, tuple) else output
                if tuple(z.shape) != (1, 32 * 24 * 24, self.base.dim):
                    raise ValueError(f"64-frame block {index}: unexpected {tuple(z.shape)}")
                _store_pooled(out, index, z[0].reshape(32, 24, 24, self.base.dim))
                count[0] += 1
            return hook

        handles = [block.register_forward_hook(make_hook(i)) for i, block in enumerate(self.base.blocks)]
        try:
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                if self.base.spec["kind"] == "repo21":
                    self.base.encoder(x, masks=None)
                else:
                    enc = self.base.encoder
                    h = enc.embeddings(x.permute(0, 2, 1, 3, 4))
                    if tuple(h.shape) != (1, 32 * 24 * 24, self.base.dim):
                        raise ValueError(f"64-frame HF embeddings: {tuple(h.shape)}")
                    for layer in enc.layer:
                        h = layer(h, position_mask=None)[0]
        finally:
            for handle in handles:
                handle.remove()
        if count[0] != self.base.depth:
            raise ValueError(f"captured {count[0]} blocks, expected {self.base.depth}")
        return out

    def close(self):
        if hasattr(self, "base"):
            self.base.close()
            del self.base
        gc.collect()


class ImageEncoder:
    def __init__(self, row: str, device: str):
        self.core = _genesis_module("ei2")
        self.model = row.removesuffix("_frame")
        self.device = torch.device(device)
        self.spec, self.ext = self.core.build(self.model, device=device)
        layers = list(self.spec.positions)
        dims = {p: IMAGE_DIMS[self.model] for p in layers}
        if self.model == "vggt_1b":
            dims["enc"] = 1024
        self.metadata = _metadata(
            row, layers, max(dims.values()), IMAGE_INDICES, self.core.GEOM[self.model]["side"],
            registry_model=self.model, layer_dims=dims, resize=self.spec.resize_name(),
            precision=self.spec.precision, frames_per_forward=1,
            padding="zero channels to maximum layer dimension; no spatial padding",
        )

    @torch.inference_mode()
    def encode(self, rgb: np.ndarray) -> dict[str, np.ndarray]:
        _check_rgb(rgb)
        out = _outputs(self.metadata)
        for t, index in enumerate(IMAGE_INDICES):
            x = self.core.frames_to_input(rgb, [index], self.spec).to(self.device, torch.float32)
            maps = self.ext.extract(x)
            for layer, position in enumerate(self.spec.positions):
                z = maps.pop(position)
                expected_dim = self.metadata["layer_dims"][position]
                if z.ndim != 4 or z.shape[0] != 1 or z.shape[-1] != expected_dim:
                    raise ValueError(f"{position}: unexpected map {tuple(z.shape)}, dim={expected_dim}")
                _store_pooled(out, layer, z, frame=t)
                del z
            del maps, x
        return out

    def close(self):
        if hasattr(self, "ext"):
            if callable(getattr(self.ext, "close", None)):
                self.ext.close()
            del self.ext
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def build_encoder(row: str, device: str = "cuda:0"):
    """Load a frame-extractor row. metadata (including output dim) is ready before encode."""
    if row not in ROWS:
        raise ValueError(f"unknown T04 row {row!r}; expected one of {ROWS}")
    return VJEPAEncoder(row, device) if row in VJEPA_ROWS else ImageEncoder(row, device)
