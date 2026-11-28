"""部分模型模块的共用小工具（不是模型模块，SPECS 为空，registry 可忽略）。

只做与 common 接口无关的事情：spec 字段读取、hook 抓取多层输出、模块查找、候选层名、第三方源码路径。
池化 / letterbox / store 写入一律由 common 做，这里不碰。
"""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

SPECS: dict[str, Any] = {}

ROOT = Path(os.environ.get('DATA_ROOT', '.'))
MODELSCOPE_DIR = str(ROOT / "cache/hf/modelscope/models")
HF_HUB_DIR = ROOT / "cache/hf/hub"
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
    ex.setdefault("executor", "E-B")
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
    """按名字后缀找子模块（兼容 transformers 不同版本是否包一层 vision_model）。"""
    for name, mod in model.named_modules():
        if name == dotted_suffix or name.endswith("." + dotted_suffix):
            return mod
    raise AttributeError(f"{type(model).__name__} 中找不到子模块 *{dotted_suffix}")


def check_input(x: torch.Tensor, side: Any, multiple: int) -> None:
    """side: 允许的方形边长（int 或 int 集合；None 不查）。"""
    if x.ndim != 4 or x.shape[1] != 3:
        raise ValueError(f"期望 [B,3,H,W]，得到 {tuple(x.shape)}")
    h, w = int(x.shape[-2]), int(x.shape[-1])
    sides = None if side is None else ({int(side)} if isinstance(side, int) else {int(v) for v in side})
    if h != w or (sides is not None and h not in sides):
        raise ValueError(f"输入 {h}x{w} 不是允许的方形边长 {sides}（common 应已 letterbox 并缩放到 spec.side_for(task)）")
    if h % multiple or w % multiple:
        raise ValueError(f"输入 {h}x{w} 不是 patch {multiple} 的整数倍")
    if not torch.is_floating_point(x):
        raise ValueError("输入必须是 [0,1] 浮点张量")


class HookedExtractor:
    """带 forward hook 的提取器基类：一次前向把各候选 block 的输出抓到 self._captured。"""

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
            "executor": "E-B",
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
