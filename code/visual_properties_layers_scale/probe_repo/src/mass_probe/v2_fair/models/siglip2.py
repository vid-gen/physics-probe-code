"""v2_fair extractor: three SigLIP 2 checkpoints.

Models (name -> description):
* ``siglip2_base_512``      google/siglip2-base-patch16-512, classic SiglipVisionModel, 512 square input -> 32x32, L=12.
* ``siglip2_so400m_512``    google/siglip2-so400m-patch16-512, as above, L=27.
* ``siglip2_so400m_naflex`` google/siglip2-so400m-patch16-naflex, Siglip2VisionModel (NaFlex),
  max_num_patches=256: input letterbox square 256 -> 16x16. Mass leaderboard main row; the material rows are sensitivity rows (ranked=False,
  not in the material global drop set, see spec.extra["ranked_by_task"] / ["exclude_from_invalid_union"]).
* ``siglip2_so400m_naflex1024`` same checkpoint, max_num_patches=1024: square 512 -> 32x32,
  material only; the naflex main row of the material leaderboard (ranked=True).

Correspondence with v1 (v1 code: features/backbone_adapter.py SiglipBackbone / Siglip2NaflexBackbone, scripts/42):
* normalisation mean=std=0.5 (preprocessor_config), fp32 weights + bf16 autocast (v1 scripts/42:154-155).
* v1 only used the last layer ``last_hidden_state`` (= last encoder layer output after ``post_layernorm``).
  v2 candidate layers = common.candidate_layers(L); **every candidate layer goes through post_layernorm like the v1 last layer**
  (consistent with the per-layer post-norm of DINOv3 in v1); the meta records ``final_norm=True`` per position.
* input: the square [0,1] tensor already letterboxed and resized to ``input_side`` by common; this module only normalises (NaFlex additionally patchifies,
  in the same order as Siglip2ImageProcessor's convert_image_to_patches; a unit test checks bit equality).
"""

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
               "batch_note": "mass batch sizes as in v1 scripts/42 (base 32 / so400m 16 / naflex 16, row_id order): under bf16 autocast the base/naflex outputs depend on batch composition (pooled vectors differ by ~0.3-0.8% relative); identical batch composition reproduces v1 bit for bit"},
    ),
    "siglip2_so400m_512": base.make_spec(
        name="siglip2_so400m_512", family="siglip2", input_side=512, num_layers=27,
        precision="fp32 weights + bf16 autocast", weights_dir=f"{MS}/google--siglip2-so400m-patch16-512/snapshots/master",
        env="diffusion_encoder", resize="tv_bicubic_aa", batch_size=16, batch_size_material=8,
        extra={"arch": "siglip", "patch_size": 16, "hf_id": "google/siglip2-so400m-patch16-512",
               "v1_resize": "bicubic+antialias on uint8 to 512 (v1 _siglip_transform), same as tv_bicubic_aa",
               "batch_note": "mass batch sizes as in v1 scripts/42 (base 32 / so400m 16 / naflex 16, row_id order): under bf16 autocast the base/naflex outputs depend on batch composition (pooled vectors differ by ~0.3-0.8% relative); identical batch composition reproduces v1 bit for bit"},
    ),
    "siglip2_so400m_naflex": base.make_spec(
        name="siglip2_so400m_naflex", family="siglip2", input_side=256, num_layers=27,
        precision="fp32 weights + bf16 autocast",
        weights_dir=f"{MS}/google--siglip2-so400m-patch16-naflex/snapshots/master", env="diffusion_encoder",
        resize="tv_bilinear_aa", batch_size=16, batch_size_material=16,
        extra={"arch": "siglip2_naflex", "patch_size": 16, "max_num_patches": 256,
               "v1_resize": "v1 passed the full-resolution square PIL to Siglip2ImageProcessorFast (resample=2 bilinear+antialias) resized to 256; v2 resizes with common tv_bilinear_aa",
               "hf_id": "google/siglip2-so400m-patch16-naflex",
               "ranked": True,
               "ranked_by_task": {"mass136": True, "abo_material": False, "paco_material": False},
               "exclude_from_invalid_union": True,
               "role_by_task": {"mass136": "mass leaderboard main row (naflex-256)",
                                "abo_material": "material sensitivity row (naflex-256, ranked=False, not in the global drop set; material main row = siglip2_so400m_naflex1024)",
                                "paco_material": "material sensitivity row (naflex-256, ranked=False, not in the global drop set; material main row = siglip2_so400m_naflex1024)"},
               "role_decision": "naflex1024_material_main_row"},
    ),
    "siglip2_so400m_naflex1024": base.make_spec(
        name="siglip2_so400m_naflex1024", family="siglip2", input_side=512, num_layers=27,
        precision="fp32 weights + bf16 autocast",
        weights_dir=f"{MS}/google--siglip2-so400m-patch16-naflex/snapshots/master", env="diffusion_encoder",
        tasks=("abo_material", "paco_material"), material_side=512,
        resize="tv_bilinear_aa", batch_size=16, batch_size_material=8,
        extra={"arch": "siglip2_naflex", "patch_size": 16, "max_num_patches": 1024,
               "hf_id": "google/siglip2-so400m-patch16-naflex",
               "ranked": True,
               "ranked_by_task": {"abo_material": True, "paco_material": True},
               "exclude_from_invalid_union": False,
               "role_by_task": {"abo_material": "material leaderboard main row (naflex-1024, max_num_patches=1024, square 512 -> 32x32)",
                                "paco_material": "material leaderboard main row (naflex-1024, max_num_patches=1024, square 512 -> 32x32)"},
               "role_decision": "naflex1024_material_main_row",
               "note": "material leaderboard naflex main row (naflex-1024); the mass leaderboard naflex main row is siglip2_so400m_naflex (256)"},
    ),
}


def naflex_patchify(x: torch.Tensor, patch: int) -> torch.Tensor:
    """``[B,3,H,W]`` -> ``[B, nh*nw, patch*patch*3]``, same order as Siglip2ImageProcessor.convert_image_to_patches.

    processor: ``image.reshape(C, nh, p, nw, p).permute(1, 3, 2, 4, 0).reshape(nh*nw, p*p*C)`` (row-major patches,
    (py, px, c) order inside a patch).
    """
    b, c, h, w = x.shape
    nh, nw = h // patch, w // patch
    t = x.reshape(b, c, nh, patch, nw, patch).permute(0, 2, 4, 3, 5, 1)
    return t.reshape(b, nh * nw, patch * patch * c)


class Siglip2Extractor(base.HookedExtractor):
    """Multi-layer token-grid extractor for SigLIP / SigLIP2-NaFlex (all candidate layers from one forward pass)."""

    def __init__(self, spec: Any, device: str | torch.device = "cuda:0") -> None:
        super().__init__(spec, device)
        ex = base.spec_extra(spec)
        self.arch = ex["arch"]
        self.patch = int(ex["patch_size"])
        wd = str(base.spec_get(spec, "weights_dir"))
        if self.arch == "siglip":
            from transformers import SiglipVisionModel

            model = SiglipVisionModel.from_pretrained(wd, local_files_only=True, dtype=torch.float32)
        else:
            from transformers import Siglip2VisionModel

            model = Siglip2VisionModel.from_pretrained(wd, local_files_only=True, dtype=torch.float32)
            self.max_num_patches = int(ex["max_num_patches"])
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
        if self.arch == "siglip2_naflex":
            self.meta["max_num_patches"] = self.max_num_patches
        for k in ("ranked", "ranked_by_task", "exclude_from_invalid_union", "role_by_task", "g1_decision"):
            if k in ex:
                self.meta[k] = ex[k]

    @torch.inference_mode()
    def extract(self, x: torch.Tensor, sigma: float | None = None, seed: int | None = None) -> dict[str, torch.Tensor]:
        base.check_input(x, self.allowed_sides, self.patch)
        b, _, h, w = x.shape
        gh, gw = h // self.patch, w // self.patch
        xn = (x.to(self.device, torch.float32) - self.mean) / self.std
        self._captured.clear()
        with torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype):
            if self.arch == "siglip":
                res = self.model(pixel_values=xn)
            else:
                if gh * gw > self.max_num_patches:
                    raise ValueError(f"naflex grid {gh}x{gw} exceeds max_num_patches={self.max_num_patches}")
                pv = naflex_patchify(xn, self.patch)
                n = pv.shape[1]
                mask = torch.ones(b, n, dtype=torch.long, device=self.device)
                shapes = torch.tensor([[gh, gw]] * b, dtype=torch.long, device=self.device)
                res = self.model(pixel_values=pv, pixel_attention_mask=mask, spatial_shapes=shapes)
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
