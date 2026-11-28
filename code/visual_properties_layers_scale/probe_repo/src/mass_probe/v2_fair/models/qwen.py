"""v2_fair extractor: Qwen2.5-VL-7B vision tower.

Correspondence with v1 (features/qwen_vision_adapter.py, scripts/44_extract_abo_qwen_features.py):
* only the vision tower Qwen2_5_VisionTransformerPretrainedModel is built, reading ``visual.*`` from the sharded safetensors (the 7B LLM is not instantiated).
* bf16 weights + bf16 autocast (v1 44_qwen:115).
* representation = premerge: block output (1280-d, patch 14 grid), before the merger, **no final norm** (the Qwen vision tower has no post-norm;
  the ln_q inside the merger belongs to the merger). v1 only used the last layer L32; v2 candidate layers = common.candidate_layers(32) = {8,16,24,32},
  outputs of blocks[k-1] are captured with hooks in the same forward pass, all ``final_norm=False`` (same as the v1 last layer).
* token order: block outputs are in window order (re-ordered by 2x2 merge units); the inverse permutation of get_vision_window_index restores
  row-major [gh, gw] grid (same as v1 build_premerge_grid); with several images per batch window_index carries image offsets, the whole sequence is inverse-permuted and then split per image.
* input: the square [0,1] tensor from common (side = input_side, must be a multiple of 28); normalised with the processor's image_mean/std,
  then the processor's own ``patchify`` is called (temporal_patch_size=2 duplicates the frame), matching the v1 processor output with min=max_pixels=side^2
  (the processor's resize is the identity in this setting; checked by a unit test).
"""

from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Any

import torch

from mass_probe.v2_fair.models import _e_b_base as base

MS = base.MODELSCOPE_DIR

SPECS = {
    "qwen25vl_7b_vision": base.make_spec(
        name="qwen25vl_7b_vision", family="qwen", input_side=252, num_layers=32,
        precision="bf16 weights + bf16 autocast",
        weights_dir=f"{MS}/Qwen--Qwen2.5-VL-7B-Instruct/snapshots/master", env="diffusion_encoder",
        material_side=504, resize="pil_bicubic", batch_size=16, batch_size_material=8,
        model_dtype="bfloat16", autocast_dtype="bfloat16",
        extra={"patch_size": 14, "multiple": 28, "hf_id": "Qwen/Qwen2.5-VL-7B-Instruct",
               "v1_resize": "mass: letterbox square PIL BICUBIC to 252 (v1 44_qwen:66-68), = pil_bicubic; "
                            "material: v1 short side 504 keeping aspect ratio (processor smart_resize), v2 letterbox square 504",
               "material_side_note": "material side = v1 native material side 504 (mass uses 252)"},
    ),
}


class QwenExtractor(base.HookedExtractor):
    def __init__(self, spec: Any, device: str | torch.device = "cuda:0") -> None:
        super().__init__(spec, device)
        from safetensors import safe_open
        from transformers import AutoConfig, AutoImageProcessor
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel

        wd = Path(str(base.spec_get(spec, "weights_dir")))
        self.model_dtype = torch.bfloat16
        cfg = AutoConfig.from_pretrained(str(wd))
        vcfg = cfg.vision_config
        model = Qwen2_5_VisionTransformerPretrainedModel._from_config(vcfg, dtype=self.model_dtype)
        shards = sorted(glob.glob(str(wd / "model-*-of-*.safetensors"))) or sorted(glob.glob(str(wd / "*.safetensors")))
        index_file = wd / "model.safetensors.index.json"
        if index_file.is_file():
            wm = json.loads(index_file.read_text())["weight_map"]
            need = sorted({v for k, v in wm.items() if k.startswith("visual.")})
            shards = [str(wd / s) for s in need]
        state: dict[str, torch.Tensor] = {}
        for shard in shards:
            with safe_open(shard, framework="pt", device="cpu") as fh:
                for key in fh.keys():
                    if key.startswith("visual."):
                        state[key[len("visual."):]] = fh.get_tensor(key).to(self.model_dtype)
        missing, unexpected = model.load_state_dict(state, strict=False)
        real_missing = [k for k in missing if "inv_freq" not in k]
        if real_missing or unexpected:
            raise RuntimeError(f"Qwen visual weights incomplete: missing={real_missing[:5]} unexpected={unexpected[:5]}")
        self.n_visual_tensors = len(state)
        del state
        model.eval().requires_grad_(False)
        self.model = model.to(self.device)
        self.processor = AutoImageProcessor.from_pretrained(str(wd))
        self.patch = int(vcfg.patch_size)
        self.merge = int(vcfg.spatial_merge_size)
        self.tps = int(vcfg.temporal_patch_size)
        self.window_size = int(vcfg.window_size)
        self.embed_dim = int(vcfg.hidden_size)
        self.num_layers = int(vcfg.depth)
        self.layer_idx = base.candidate_layer_numbers(self.num_layers)
        self.positions = [base.layer_pos_name(k) for k in self.layer_idx]
        self.register_layer_hooks({p: self.model.blocks[k - 1] for p, k in zip(self.positions, self.layer_idx)})
        mean = [float(v) for v in self.processor.image_mean]
        std = [float(v) for v in self.processor.image_std]
        self.mean = torch.tensor(mean, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=self.device).view(1, 3, 1, 1)
        self.meta.update(
            {
                "model_class": type(self.model).__name__,
                "processor_class": type(self.processor).__name__,
                "embed_dim": self.embed_dim,
                "num_layers": self.num_layers,
                "patch_size": self.patch,
                "merge_size": self.merge,
                "temporal_patch_size": self.tps,
                "window_size": self.window_size,
                "image_mean": mean,
                "image_std": std,
                "n_visual_tensors": self.n_visual_tensors,
                "model_dtype": "bfloat16",
                "autocast_dtype": "bfloat16",
                "representation": "premerge (block output before the merger, 1280-d, patch14 grid)",
                "forward": "per-image forward (batch=1, same as v1; batching in bf16 gives a relative difference of ~0.1 at L32)",
                "positions": {
                    p: {"block_1based": k, "final_norm": False,
                        "def": f"blocks[{k - 1}] output (window order restored to the row-major grid), no final norm (same as v1 L32)",
                        "dim": self.embed_dim}
                    for p, k in zip(self.positions, self.layer_idx)
                },
            }
        )

    @torch.inference_mode()
    def extract(self, x: torch.Tensor, sigma: float | None = None, seed: int | None = None) -> dict[str, torch.Tensor]:
        """Per-image forward (bit-identical to v1 batch=1, and the result does not depend on other images in the batch).

        Concatenating several images into one sequence (cu_seqlens segments) is mathematically equivalent, but the Qwen vision tower has very large activations (|x| up to ~1e4 at L32);
        rounding differences from different bf16 GEMM shapes reach a relative L2 of ~0.1 at L32 (measured), so the forward is fixed to one image at a time.
        """
        base.check_input(x, self.allowed_sides, self.patch * self.merge)
        outs = [self._extract_one(x[i : i + 1]) for i in range(x.shape[0])]
        return {p: torch.cat([o[p] for o in outs]) for p in self.positions}

    def _extract_one(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        from transformers.vision_utils import get_vision_window_index

        b, _, h, w = x.shape
        gh, gw = h // self.patch, w // self.patch
        xn = (x.to(self.device, torch.float32) - self.mean) / self.std
        flat, fgh, fgw = self.processor.patchify(xn, self.patch, self.merge, self.tps)
        if (fgh, fgw) != (gh, gw):
            raise RuntimeError("patchify grid mismatch")
        pv = flat.reshape(b * gh * gw, -1).to(self.model_dtype)
        grid_thw = torch.tensor([[1, gh, gw]] * b, dtype=torch.long)
        window_index, _ = get_vision_window_index(
            grid_thw, spatial_merge_size=self.merge, window_size=self.window_size, patch_size=self.patch
        )
        reverse = torch.argsort(window_index).to(self.device)
        self._captured.clear()
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
            self.model(pv, grid_thw=grid_thw.to(self.device))
        unit = self.merge * self.merge
        lh, lw = gh // self.merge, gw // self.merge
        out: dict[str, torch.Tensor] = {}
        for p in self.positions:
            t = self._captured[p].to(torch.float32)
            t = t.reshape(b * gh * gw // unit, unit, self.embed_dim)[reverse]
            t = t.reshape(b, lh, lw, self.merge, self.merge, self.embed_dim)
            out[p] = t.permute(0, 1, 3, 2, 4, 5).reshape(b, gh, gw, self.embed_dim).contiguous()
        self._captured.clear()
        return out


def build(spec: Any, device: str | torch.device = "cuda:0") -> QwenExtractor:
    return QwenExtractor(spec, device)
