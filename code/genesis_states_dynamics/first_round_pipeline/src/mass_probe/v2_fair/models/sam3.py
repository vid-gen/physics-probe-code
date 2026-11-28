"""(Original non-English docstring omitted in the public release.)"""

from __future__ import annotations

import copy
import glob
from pathlib import Path
from typing import Any

import torch

from mass_probe.v2_fair.models import _e_b_base as base

MS = base.MODELSCOPE_DIR
SAM3_WEIGHT_PREFIX = "detector_model.vision_encoder."

SPECS = {
    "sam3": base.make_spec(
        name="sam3", family="sam3", input_side=1008, num_layers=32,
        precision="fp32 权重 + bf16 autocast",
        weights_dir=f"{MS}/facebook--sam3/snapshots/master", env="diffusion_encoder",
        resize="tv_bilinear_aa", batch_size=8, batch_size_material=8,
        extra={"v1_resize": "v1 把全分辨率方形 PIL 交给 Sam3 处理器缩到 1008；v2 由 common tv_bilinear_aa 缩放（见 S0 报告核对）",
               "patch_size": 14, "hf_id": "facebook/sam3 (modelscope 转载，sha256 与 HF 官方一致)"},
    ),
}


class Sam3Extractor(base.HookedExtractor):
    def __init__(self, spec: Any, device: str | torch.device = "cuda:0") -> None:
        super().__init__(spec, device)
        from safetensors import safe_open
        from transformers import AutoConfig, Sam3VisionModel

        wd = Path(str(base.spec_get(spec, "weights_dir")))
        cfg = AutoConfig.from_pretrained(str(wd))
        det = getattr(cfg, "detector_config", cfg)
        vcfg = copy.deepcopy(det.vision_config)
        vcfg.backbone_config.image_size = self.input_side
        model = Sam3VisionModel(vcfg)
        shards = sorted(glob.glob(str(wd / "model-*-of-*.safetensors"))) or [str(wd / "model.safetensors")]
        state: dict[str, torch.Tensor] = {}
        for shard in shards:
            with safe_open(shard, framework="pt", device="cpu") as fh:
                for key in fh.keys():
                    if key.startswith(SAM3_WEIGHT_PREFIX):
                        state[key[len(SAM3_WEIGHT_PREFIX):]] = fh.get_tensor(key).to(torch.float32)
        missing, unexpected = model.load_state_dict(state, strict=False)
        real_missing = [k for k in missing if "rope" not in k.lower() and "inv_freq" not in k.lower()]
        if real_missing or unexpected:
            raise RuntimeError(f"SAM3 vision 权重不全：missing={real_missing[:5]} unexpected={unexpected[:5]}")
        self.n_vision_tensors = len(state)
        del state
        model.eval().requires_grad_(False)
        self.model = model.to(self.device)
        self.backbone = self.model.backbone
        bcfg = vcfg.backbone_config
        self.embed_dim = int(bcfg.hidden_size)
        self.num_layers = int(bcfg.num_hidden_layers)
        self.patch = int(bcfg.patch_size)
        if self.input_side % self.patch:
            raise ValueError("SAM3 input_side 必须是 14 的倍数")
        self.layer_idx = base.candidate_layer_numbers(self.num_layers)
        self.positions = [base.layer_pos_name(k) for k in self.layer_idx]
        self.register_layer_hooks({p: self.backbone.layers[k - 1] for p, k in zip(self.positions, self.layer_idx)})
        self.mean = torch.tensor([0.5, 0.5, 0.5], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.5, 0.5, 0.5], device=self.device).view(1, 3, 1, 1)
        self.meta.update(
            {
                "model_class": type(self.model.backbone).__name__,
                "embed_dim": self.embed_dim,
                "num_layers": self.num_layers,
                "patch_size": self.patch,
                "window_size": int(bcfg.window_size),
                "global_attn_indexes": list(bcfg.global_attn_indexes),
                "n_vision_tensors": self.n_vision_tensors,
                "normalize": "mean=std=0.5",
                "model_dtype": "float32",
                "autocast_dtype": "bfloat16",
                "positions": {
                    p: {"block_1based": k, "final_norm": False,
                        "def": f"backbone.layers[{k - 1}] 输出（无 post-norm，与 v1 last_hidden_state 同取法）",
                        "dim": self.embed_dim}
                    for p, k in zip(self.positions, self.layer_idx)
                },
            }
        )

    @torch.inference_mode()
    def extract(self, x: torch.Tensor, sigma: float | None = None, seed: int | None = None) -> dict[str, torch.Tensor]:
        base.check_input(x, self.allowed_sides, self.patch)
        b, _, h, w = x.shape
        gh, gw = h // self.patch, w // self.patch
        xn = (x.to(self.device, torch.float32) - self.mean) / self.std
        self._captured.clear()
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
            self.backbone(xn)
        out: dict[str, torch.Tensor] = {}
        for p in self.positions:
            t = self._captured[p]
            out[p] = t.to(torch.float32).reshape(b, gh, gw, self.embed_dim).clone()
        self._captured.clear()
        return out


def build(spec: Any, device: str | torch.device = "cuda:0") -> Sam3Extractor:
    return Sam3Extractor(spec, device)
