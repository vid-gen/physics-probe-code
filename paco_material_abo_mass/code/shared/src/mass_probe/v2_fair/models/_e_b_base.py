"""Shared helpers for the encoder model modules (not a model module itself: SPECS is empty and the registry may ignore it).

Only handles things unrelated to the common interface: reading spec fields, capturing multi-layer outputs via hooks,
module lookup, candidate layer names and third-party source paths. Pooling / letterbox / store writing are all done
by common and are not touched here.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

SPECS: dict[str, Any] = {}

ROOT = Path(os.environ.get("DATA_ROOT", ""))
MODELSCOPE_DIR = str(Path(os.environ.get("MODEL_ROOT", str(ROOT / "cache/hf"))) / "modelscope/models")
HF_HUB_DIR = Path(os.environ.get("MODEL_ROOT", str(ROOT / "cache/hf"))) / "hub"
THIRD_PARTY_PATHS = (
    str(ROOT / "cache/v2f_pylib"),
    str(ROOT / "cache/v2f_third_party/MoGe"),
    str(ROOT / "diffusion_encoder/logs/v1/vggt_src"),
)


def add_third_party_paths() -> None:
    for p in THIRD_PARTY_PATHS:
        if p not in sys.path and Path(p).is_dir():
            sys.path.append(p)


def candidate_layer_numbers(num_layers: int) -> list[int]:
    from mass_probe.v2_fair.common import candidate_layers

    return [int(k) for k in candidate_layers(int(num_layers))]


def layer_pos_name(k: int) -> str:
    from mass_probe.v2_fair.common import layer_key

    return layer_key(int(k))


def make_spec(
    name: str,
    family: str,
    input_side: int,
    num_layers: int,
    precision: str,
    weights_dir: str,
    env: str = "diffusion_encoder",
    positions: Sequence[str] | None = None,
    tasks: Sequence[str] = ("mass136", "abo_material", "paco_material"),
    extra: dict[str, Any] | None = None,
    **kw: Any,
):
    from mass_probe.v2_fair.common import ModelSpec

    pos = tuple(positions) if positions is not None else tuple(layer_pos_name(k) for k in candidate_layer_numbers(num_layers))
    ex = dict(extra or {})
    ex.setdefault("num_layers", int(num_layers))
    ex.setdefault("tasks", list(tasks))
    ex.setdefault("executor", "v2_fair")
    ex.setdefault("validity_position", pos[-1] if pos[0] != "enc" else "enc")
    return ModelSpec(
        name=name, family=family, input_side=int(input_side), positions=pos, noise_grid=None,
        precision=precision, weights_dir=str(weights_dir), env=env, extra=ex, **kw,
    )


def spec_get(spec: Any, key: str, default: Any = None) -> Any:
    if hasattr(spec, key):
        return getattr(spec, key)
    return dict(getattr(spec, "extra", {}) or {}).get(key, default)


def spec_extra(spec: Any) -> dict[str, Any]:
    return dict(getattr(spec, "extra", {}) or {})


def find_module(model: torch.nn.Module, dotted_suffix: str) -> Any:
    """Find a submodule by name suffix (works whether or not a transformers version wraps it in vision_model)."""
    for name, mod in model.named_modules():
        if name == dotted_suffix or name.endswith("." + dotted_suffix):
            return mod
    raise AttributeError(f"no submodule *{dotted_suffix} found in {type(model).__name__}")


def check_input(x: torch.Tensor, side: Any, multiple: int) -> None:
    """side: allowed square side length (int or set of ints; None = no check)."""
    if x.ndim != 4 or x.shape[1] != 3:
        raise ValueError(f"expected [B,3,H,W], got {tuple(x.shape)}")
    h, w = int(x.shape[-2]), int(x.shape[-1])
    sides = None if side is None else ({int(side)} if isinstance(side, int) else {int(v) for v in side})
    if h != w or (sides is not None and h not in sides):
        raise ValueError(f"input {h}x{w} is not an allowed square side {sides} (common should already have letterboxed and resized to spec.side_for(task))")
    if h % multiple or w % multiple:
        raise ValueError(f"input {h}x{w} is not a multiple of patch {multiple}")
    if not torch.is_floating_point(x):
        raise ValueError("input must be a float tensor in [0,1]")


class HookedExtractor:
    """Extractor base class with forward hooks: one forward pass captures each candidate block's output into self._captured."""

    def __init__(self, spec: Any, device: str | torch.device = "cuda:0") -> None:
        self.spec = spec
        self.name = str(spec_get(spec, "name"))
        self.device = torch.device(device)
        self.input_side = int(spec_get(spec, "input_side"))
        ms = spec_get(spec, "material_side", None)
        self.allowed_sides = {self.input_side} | ({int(ms)} if ms else set())
        self._captured: dict[str, torch.Tensor] = {}
        self._hooks: list = []
        self.meta: dict[str, Any] = {
            "model": self.name,
            "family": spec_get(spec, "family"),
            "weights_dir": str(spec_get(spec, "weights_dir")),
            "precision": spec_get(spec, "precision"),
            "input_side": self.input_side,
            "material_side": int(ms) if ms else self.input_side,
            "env": spec_get(spec, "env"),
            "executor": "v2_fair",
        }

    def register_layer_hooks(self, modules: dict[str, torch.nn.Module]) -> None:
        for pos, mod in modules.items():
            def _hook(_m, _inp, out, _pos=pos):
                t = out[0] if isinstance(out, (tuple, list)) else out
                self._captured[_pos] = t

            self._hooks.append(mod.register_forward_hook(_hook))

    def describe(self) -> dict[str, Any]:
        return dict(self.meta)

    def close(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        for attr in ("model", "agg", "backbone"):
            if hasattr(self, attr):
                try:
                    delattr(self, attr)
                except AttributeError:
                    pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
