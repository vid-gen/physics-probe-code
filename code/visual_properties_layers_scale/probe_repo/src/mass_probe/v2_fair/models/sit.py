"""SiT-XL/2 and SiT-XL/2+REPA (protocol v2_fair).

Wraps v1 :class:`mass_probe.features.sit_backbone.SitFeatureExtractor` (imported for reuse only; the network is the official source vendored in v1):
SD-VAE ft-mse fp32 posterior mean x0.18215; fp32 weights + bf16 autocast (kept as in v1; fp32 is an optional switch); null class 1000, no CFG;
positions L4 / L8 / L14 / L21 / L28 (the 5 used by v1). Time fed to the network: SiT ``t=1-sigma``, REPA ``t=sigma`` (v1 convention).

Geometry (v2): material drops v1's "centroid square crop" and uses the whole-image white-background letterbox -> 512; the 32x32 token grid of a 512 input still requires
bicubic interpolation of the 16x16 sin-cos pos_embed to 32x32 (same as the v1 deviation, recorded in meta ``pos_embed``).
mass 256 uses the native 16x16 pos_embed.
"""

from __future__ import annotations

import os
from typing import Dict

from mass_probe.v2_fair.common import ModelSpec
from mass_probe.v2_fair.models.noise import NoisyLatentExtractor, common_spec_kwargs

FAMILY = "sit"
POSITIONS = ("L4", "L8", "L14", "L21", "L28")
COMPUTE_PRECISION_DEFAULT = "bf16_autocast"
COMPUTE_PRECISION = os.environ.get("V2F_SIT_COMPUTE_PRECISION", COMPUTE_PRECISION_DEFAULT).strip() or COMPUTE_PRECISION_DEFAULT
if COMPUTE_PRECISION not in ("bf16_autocast", "fp32_tf32off"):
    raise ValueError(f"V2F_SIT_COMPUTE_PRECISION={COMPUTE_PRECISION!r} (allowed: bf16_autocast, fp32_tf32off)")
_PRECISION_BY_MODE = {
    "bf16_autocast": ("fp32 weights + bf16 autocast (= v1; kept, fixed batch size mass 32 / material 8); "
                      "SD-VAE ft-mse fp32 (posterior mean x0.18215); null class 1000, no CFG"),
    "fp32_tf32off": ("fp32 weights + fp32 compute (autocast off, TF32 off) [optional switch, NOT the default; v1 = bf16 autocast]; "
                     "SD-VAE ft-mse fp32 (posterior mean x0.18215, per-image encode); null class 1000, no CFG"),
}
_PRECISION = _PRECISION_BY_MODE[COMPUTE_PRECISION]


def _v1spec(name: str):
    from mass_probe.features.sit_backbone import SIT_SPECS

    return SIT_SPECS[name]


def _spec(name: str, repo: str, t_conv: str) -> ModelSpec:
    s = _v1spec(name)
    return ModelSpec(
        name=name, family=FAMILY, positions=POSITIONS, precision=_PRECISION, weights_dir=s.weights_dir,
        batch_size=32, batch_size_material=8, model_dtype="float32",
        autocast_dtype=("bfloat16" if COMPUTE_PRECISION == "bf16_autocast" else None),
        extra={
            "validity_position": "L28",
            "repo_id": repo, "approx_params_m": 675.1, "arch": "sit", "variant": s.variant, "vae_dir": s.vae_dir,
            "v1_backbone": "mass_probe.features.sit_backbone.SitFeatureExtractor", "timestep_input": t_conv,
            "pos_embed": {"256": "sincos16_native", "512": "sincos16_interp_bicubic_32 (timm resample_abs_pos_embed, "
                                                          "same as the v1 protocol deviation)"},
            "material_geometry_change": "v1 centroid square crop -> v2 whole-image letterbox 512",
            "compute_precision": COMPUTE_PRECISION, "v1_precision": "fp32 weights + bf16 autocast",
            "compute_precision_switch": "env V2F_SIT_COMPUTE_PRECISION in {bf16_autocast (default), fp32_tf32off (optional, unused)}",
            "batch_size_fixed": {"mass136": 32, "material": 8, "note": "= v1; bf16 output depends on batch shape (protocol decision)"},
        },
        **common_spec_kwargs(),
    )


SPECS: Dict[str, ModelSpec] = {
    "sit_xl2": _spec("sit_xl2", "AI-ModelScope/SiT-XL-2-256 (= willisma/SiT SiT-XL-2-256.pt)", "t_model = 1 - sigma"),
    "sit_xl2_repa": _spec("sit_xl2_repa", "sihyun-yu/REPA last.pt (SiT-XL/2 + REPA 4M iter; Dropbox)", "t_model = sigma"),
}


class SitExtractor(NoisyLatentExtractor):
    kind = "flow"

    def __init__(self, spec: ModelSpec, device: str = "cuda:0") -> None:
        import torch

        from mass_probe.features.sit_backbone import SitFeatureExtractor

        super().__init__()
        self.spec = spec
        self.positions = tuple(spec.positions)
        self.noise_seeds = tuple(spec.noise_seeds)
        self.v1 = SitFeatureExtractor(_v1spec(spec.name), task="mass", device=device, autocast_dtype=torch.bfloat16,
                                      noise_seeds=self.noise_seeds, positions=self.positions)
        self.set_compute_precision(str(spec.extra.get("compute_precision", COMPUTE_PRECISION_DEFAULT)))


def build(spec: ModelSpec, device: str = "cuda:0") -> SitExtractor:
    return SitExtractor(spec, device)
