"""SigLIP 2 Base feature extraction with post-normalized patch tokens at each selected layer."""

from __future__ import annotations

from typing import Any

import torch

from mass_probe.v2_fair.models import _e_b_base as base

MS = base.MODELSCOPE_DIR

SPECS = {
    "siglip2_base_512": base.make_spec(
        name="siglip2_base_512", family="siglip2", input_side=512, num_layers=12,
        precision="fp32 weights + bf16 autocast", weights_dir=f"{MS}/google--siglip2-base-patch16-512/snapshots/master",
        env="diffusion_encoder", resize="tv_bicubic_aa", batch_size=32, batch_size_material=16,
        extra={"arch": "siglip", "patch_size": 16, "hf_id": "google/siglip2-base-patch16-512",
               "v1_resize": "bicubic+antialias on uint8 to 512 (v1 _siglip_transform), same as tv_bicubic_aa",
               "batch_note": "Use the same batch composition for reproducible bf16 outputs."},
    ),
}


class Siglip2Extractor(base.HookedExtractor):
    """Return the selected spatial feature grids in a single forward pass."""

    def __init__(self, spec: Any, device: str | torch.device = "cuda:0") -> None:
        super().__init__(spec, device)
        ex = base.spec_extra(spec)
        self.arch = ex["arch"]
        self.patch = int(ex["patch_size"])
        wd = str(base.spec_get(spec, "weights_dir"))
        from transformers import SiglipVisionModel

        model = SiglipVisionModel.from_pretrained(wd, local_files_only=True, dtype=torch.float32)
        model.eval().requires_grad_(False)
        self.model = model.to(self.device)
        cfg = self.model.config
        self.embed_dim = int(cfg.hidden_size)
        self.num_layers = int(cfg.num_hidden_layers)
        if self.num_layers != int(base.spec_get(spec, "num_layers", self.num_layers)):
            raise RuntimeError(f"{self.name}: config layer count {self.num_layers} does not match the spec")
        self.post_layernorm = base.find_module(self.model, "post_layernorm")
        layers = base.find_module(self.model, "encoder.layers")
        self.layer_idx = base.candidate_layer_numbers(self.num_layers)
        self.positions = [base.layer_pos_name(k) for k in self.layer_idx]
        self.register_layer_hooks({p: layers[k - 1] for p, k in zip(self.positions, self.layer_idx)})
        self.mean = torch.tensor([0.5, 0.5, 0.5], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.5, 0.5, 0.5], device=self.device).view(1, 3, 1, 1)
        self.autocast_dtype = torch.bfloat16
        self.last_globals: dict[str, torch.Tensor] = {}
        self.meta.update(
            {
                "arch": self.arch,
                "model_class": type(self.model).__name__,
                "embed_dim": self.embed_dim,
                "num_layers": self.num_layers,
                "patch_size": self.patch,
                "normalize": "mean=std=0.5",
                "model_dtype": "float32",
                "autocast_dtype": "bfloat16",
                "positions": {
                    p: {"block_1based": k, "final_norm": True,
                        "def": f"encoder.layers[{k - 1}] output -> post_layernorm (same processing as the v1 last-layer last_hidden_state)",
                        "dim": self.embed_dim}
                    for p, k in zip(self.positions, self.layer_idx)
                },
                "globals": f"cls only for the last layer {self.positions[-1]}: pooler_output (attention-pooling head, same as v1 cls)",
            }
        )

    @torch.inference_mode()
    def extract(self, x: torch.Tensor, sigma: float | None = None, seed: int | None = None) -> dict[str, torch.Tensor]:
        base.check_input(x, self.allowed_sides, self.patch)
        b, _, h, w = x.shape
        gh, gw = h // self.patch, w // self.patch
        xn = (x.to(self.device, torch.float32) - self.mean) / self.std
        self._captured.clear()
        with torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype):
            res = self.model(pixel_values=xn)
            out: dict[str, torch.Tensor] = {}
            for p in self.positions:
                t = self._captured[p]
                t = self.post_layernorm(t)
                out[p] = t.to(torch.float32).reshape(b, gh, gw, self.embed_dim).clone()
            self.last_globals = {self.positions[-1]: res.pooler_output.to(torch.float32).clone()}
        self._captured.clear()
        return out


def build(spec: Any, device: str | torch.device = "cuda:0") -> Siglip2Extractor:
    return Siglip2Extractor(spec, device)
