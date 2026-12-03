"""v2_fair extractor: VGGT-1B, single frame.

Correspondence with v1 (features/vggt_adapter.py VGGTBackbone, scripts/66, 67):
* Weights HF facebook/VGGT-1B@860abec model.safetensors (sha256 f164acf6...), code facebookresearch/vggt@a288dd0
  (v1 archived source copy $DATA_ROOT/diffusion_encoder/logs/v1/vggt_src, added to sys.path at build time); only the
  Aggregator is built, loaded strictly.
* Full fp32, autocast off, TF32 off (v1 strict_fp32=True); input RGB [0,1], ImageNet normalisation is done inside the
  Aggregator.
* Candidate positions identical to v1: {enc, L6, L12, L18, L24}:
  - enc = patch encoder (DINOv2 ViT-L/14 reg4) ``x_norm_patchtokens`` (after the final LayerNorm, 1024-d);
  - L6/L12/L18/L24 = output cat(frame, global) of the k-th aggregator block pair (2048-d), with the first 5 special
    tokens removed, **no final norm**.
* Input: the square [0,1] tensor produced by common (v1 mass: 518 -> 37x37).
"""

from __future__ import annotations

from typing import Any

import torch

from mass_probe.v2_fair.models import _e_b_base as base

VGGT_REV = "860abec7937da0a4c03c41d3c269c366e82abdf9"
VGGT_DIR = base.HF_HUB_DIR / "models--facebook--VGGT-1B" / "snapshots" / VGGT_REV
VGGT_POSITIONS = ("enc", "L6", "L12", "L18", "L24")
VGGT_AGG_LAYER_INDEX = {"L6": 5, "L12": 11, "L18": 17, "L24": 23}
VGGT_DIMS = {"enc": 1024, "L6": 2048, "L12": 2048, "L18": 2048, "L24": 2048}
PATCH_START_IDX = 5

SPECS = {
    "vggt_1b": base.make_spec(
        name="vggt_1b", family="vggt", input_side=518, num_layers=24, positions=VGGT_POSITIONS,
        precision="fp32 weights, no autocast, TF32 off", weights_dir=str(VGGT_DIR), env="diffusion_encoder",
        material_side=518, resize="tv_bilinear_aa", batch_size=8, batch_size_material=8,
        model_dtype="float32", autocast_dtype=None,
        extra={"v1_resize": "mass: letterbox square uint8 bilinear+antialias to 518 (v1 script 66 uses build_rgb_transform), = tv_bilinear_aa; "
                            "material: v1 short side 518 keeping aspect ratio, v2 letterbox square 518",
               "patch_size": 14, "hf_id": f"facebook/VGGT-1B@{VGGT_REV}", "vggt_commit": "a288dd0"},
    ),
}


class VGGTExtractor(base.HookedExtractor):
    def __init__(self, spec: Any, device: str | torch.device = "cuda:0") -> None:
        super().__init__(spec, device)
        base.add_third_party_paths()
        from safetensors.torch import load_file
        from vggt.models.aggregator import Aggregator

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        wd = base.spec_get(spec, "weights_dir")
        agg = Aggregator(img_size=518, patch_size=14, embed_dim=1024)
        sd = load_file(f"{wd}/model.safetensors")
        agg_sd = {k[len("aggregator."):]: v for k, v in sd.items() if k.startswith("aggregator.")}
        n_agg = len(agg_sd)
        agg.load_state_dict(agg_sd, strict=True)
        del sd, agg_sd
        agg = agg.to(self.device).to(torch.float32).eval().requires_grad_(False)
        if int(agg.patch_start_idx) != PATCH_START_IDX:
            raise RuntimeError(f"unexpected patch_start_idx {agg.patch_start_idx}")
        agg.cached_layer_indices = set(VGGT_AGG_LAYER_INDEX.values())
        self.agg = agg
        self.patch = 14
        self.positions = list(VGGT_POSITIONS)
        self.last_globals: dict[str, torch.Tensor] = {}

        def _hook(_m, _inp, out):
            self._captured["enc"] = out["x_norm_patchtokens"]
            self._captured["enc_cls"] = out["x_norm_clstoken"]

        self._hooks.append(agg.patch_embed.register_forward_hook(_hook))
        self.meta.update(
            {
                "module": "vggt.models.aggregator.Aggregator (heads not loaded)",
                "n_aggregator_tensors_loaded_strict": n_agg,
                "model_dtype": "float32",
                "autocast_dtype": None,
                "tf32_disabled": True,
                "normalize": "ImageNet mean/std inside the Aggregator (no external normalisation)",
                "frames_per_forward": 1,
                "globals": "enc: x_norm_clstoken; L*: camera token (same as v1 cls)",
                "positions": {
                    "enc": {"final_norm": True, "dim": 1024,
                            "def": "patch encoder x_norm_patchtokens (DINOv2 final LayerNorm, same as v1 enc)"},
                    **{p: {"final_norm": False, "dim": 2048, "agg_index_0based": i,
                           "def": f"aggregator block-pair {i + 1} output cat(frame, global), first 5 special tokens removed, no final norm (same as v1)"}
                       for p, i in VGGT_AGG_LAYER_INDEX.items()},
                },
            }
        )

    @torch.inference_mode()
    def extract(self, x: torch.Tensor, sigma: float | None = None, seed: int | None = None) -> dict[str, torch.Tensor]:
        base.check_input(x, self.allowed_sides, self.patch)
        b, _, h, w = x.shape
        gh, gw = h // self.patch, w // self.patch
        n = gh * gw
        self._captured.clear()
        with torch.autocast(device_type=self.device.type, enabled=False):
            out_list, psi = self.agg(x.to(self.device, torch.float32)[:, None])
        if int(psi) != PATCH_START_IDX:
            raise RuntimeError(f"patch_start_idx {psi}")
        out: dict[str, torch.Tensor] = {}
        enc = self._captured["enc"]
        if tuple(enc.shape) != (b, n, 1024):
            raise RuntimeError(f"enc {tuple(enc.shape)}")
        out["enc"] = enc.reshape(b, gh, gw, 1024).to(torch.float32).clone()
        self.last_globals = {"enc": self._captured["enc_cls"].reshape(b, 1024).to(torch.float32).clone()}
        for p, i in VGGT_AGG_LAYER_INDEX.items():
            t = out_list[i]
            if t is None or tuple(t.shape) != (b, 1, PATCH_START_IDX + n, 2048):
                raise RuntimeError(f"{p}: {None if t is None else tuple(t.shape)}")
            out[p] = t[:, 0, PATCH_START_IDX:].reshape(b, gh, gw, 2048).to(torch.float32).clone()
            self.last_globals[p] = t[:, 0, 0].to(torch.float32).clone()
        del out_list
        self._captured.clear()
        return out


def build(spec: Any, device: str | torch.device = "cuda:0") -> VGGTExtractor:
    return VGGTExtractor(spec, device)
