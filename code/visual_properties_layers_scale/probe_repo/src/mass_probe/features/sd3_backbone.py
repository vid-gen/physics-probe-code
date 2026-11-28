"""Frozen Stable Diffusion 3.5-medium (MMDiT-X) feature adapter (DIFT-style) for the mass / material probes.

Plan: ``$ROOT/diffusion_encoder/plans/flow_plan_v1.0.txt`` sections 1 / 1.2 (fixed
representation definition).  Public API identical to
:class:`mass_probe.features.diffusion_backbone.DiffusionFeatureExtractor`
(``encode / decode / noise / add_noise / features_from_latents / extract /
feature_dims / positions / describe / close / weights_dir / noise_seeds /
num_parameters``), structure copied from :mod:`mass_probe.features.flux_backbone`.

Model: ``stabilityai/stable-diffusion-3.5-medium`` (HF gated; loaded from the
modelscope mirror ``AI-ModelScope/stable-diffusion-3.5-medium`` in diffusers
layout, T5 not downloaded).  ``SD3Transformer2DModel``: 24 ``JointTransformerBlock``
(dual-stream; blocks 0-12 add an image-only self-attention), hidden 1536, patch 2,
``pos_embed_max_size`` 384 (centre-cropped per input size).

Representation (diffusers 0.40 conventions; file:line evidence in the execution log)
-----------------------------------------------------------------------------------
``image in [-1, 1]`` -> SD3 VAE encoder (16 channels, /8, fp32) posterior **mean**
-> ``x0 = (mean - shift_factor) * scaling_factor`` (``pipeline_stable_diffusion_3_img2img.py``)
-> rectified-flow forward ``x_sigma = (1 - sigma) x0 + sigma eps`` (=
``FlowMatchEulerDiscreteScheduler.scale_noise``), **no** shift applied to sigma
-> **one** transformer forward with ``timestep = 1000 * sigma`` (the pipeline passes
``sigmas * num_train_timesteps``; ``Timesteps`` has scale 1) and empty-prompt
conditioning, no CFG -> image-stream ``hidden_states`` captured by forward hooks.

Empty-prompt conditioning (= ``StableDiffusion3Pipeline.encode_prompt("")`` with
``text_encoder_3 = None``): CLIP-L and CLIP-G (``CLIPTextModelWithProjection``)
on ``""`` padded to 77; sequence = ``cat(penultimate_L [77,768], penultimate_G
[77,1280])`` zero-padded on the channel axis to 4096, then concatenated along the
sequence axis with the T5 placeholder ``zeros(256, 4096)`` -> ``[1, 333, 4096]``;
``pooled_projections = cat(text_embeds_L [768], text_embeds_G [1280])`` -> ``[1, 2048]``.

Noise levels: the store keys keep the shared ``<pos>_t<t>`` scheme with
``sigma = t / 1000``; the flow plan grid (equal-SNR to DiT's linear-beta schedule)
is ``t in {0, 150, 255, 420, 671}`` (mass) / ``{150, 255, 420}`` (material).  For
``t > 0`` the K = 4 fixed noise draws (seed 1000 + k, CPU generator on the latent
shape ``[16, h, w]``) are averaged; ``t = 0`` is a single noiseless forward.

Layer positions (1-based depths): ``L6 / L9 / L12 / L15 / L18 / L24`` = image-stream
``hidden_states`` returned by ``transformer_blocks[d - 1]``.  Every block returns
``(encoder_hidden_states, hidden_states)``; the last block (``context_pre_only``)
returns ``(None, hidden_states)``, so ``output[1]`` is the image stream for all six
(before ``norm_out``).  Tokens are row-major on ``(H/16, W/16)`` (``PatchEmbed``:
conv stride 2 then ``flatten(2).transpose(1, 2)``).

Every returned feature map is ``[B, 1536, H/16, W/16]`` float32.  ``diffusers`` /
``transformers`` are imported lazily, so importing this module works without them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from mass_probe.features.diffusion_backbone import (
    EMPTY_PROMPT,
    NOISE_SEEDS,
    layer_key,
    parse_layer_key,
    psnr,
    to_m11,
)
from mass_probe.paths import MS_MODELS_DIR as _MS_DIR

__all__ = [
    "NOISE_SEEDS",
    "SD3_BLOCK_DEPTHS",
    "SD3_CLIP_MAX_LENGTH",
    "SD3_MASS_TIMESTEPS",
    "SD3_MATERIAL_TIMESTEPS",
    "SD3_PIXEL_STRIDE",
    "SD3_POSITIONS",
    "SD3_SPECS",
    "SD3_T5_MAX_SEQUENCE_LENGTH",
    "Sd3FeatureExtractor",
    "Sd3ModelSpec",
    "build_empty_prompt_embeds",
    "flow_add_noise",
    "layer_key",
    "parse_layer_key",
    "psnr",
    "sd3_model_timestep",
    "sd3_position_target",
    "sd3_sigma",
    "to_m11",
    "tokens_to_map",
]

SD3_BLOCK_DEPTHS: tuple[int, ...] = (6, 9, 12, 15, 18, 24)
SD3_POSITIONS: tuple[str, ...] = tuple(f"L{d}" for d in SD3_BLOCK_DEPTHS)
SD3_MASS_TIMESTEPS: tuple[int, ...] = (0, 150, 255, 420, 671)
SD3_MATERIAL_TIMESTEPS: tuple[int, ...] = (150, 255, 420)
SD3_T5_MAX_SEQUENCE_LENGTH: int = 256
SD3_CLIP_MAX_LENGTH: int = 77
SD3_PIXEL_STRIDE: int = 16
FORWARD_PROCESS = "rectified_flow x=(1-sigma)x0+sigma*eps, sigma=t/1000, no shift; transformer timestep=1000*sigma"

_SD35M = f"{_MS_DIR}/AI-ModelScope--stable-diffusion-3.5-medium/snapshots/master"


@dataclass(frozen=True)
class Sd3ModelSpec:
    """Static description of the SD3 encoder (same attributes as ``DiffusionModelSpec``)."""

    name: str
    display: str
    arch: str
    repo_id: str
    weights_dir: str
    weights_dir_material: str
    approx_params_m: float
    fp16_variant: bool = False
    hidden_dim: int = 1536

    @property
    def positions(self) -> tuple[str, ...]:
        return SD3_POSITIONS

    @property
    def family(self) -> str:
        return "diffusion"


SD3_SPECS: dict[str, Sd3ModelSpec] = {
    "sd35_medium": Sd3ModelSpec(
        "sd35_medium", "sd35_medium", "sd3",
        "AI-ModelScope/stable-diffusion-3.5-medium (= stabilityai/stable-diffusion-3.5-medium)",
        _SD35M, _SD35M, 2469.7,
    ),
}


def sd3_sigma(t: int) -> float:
    """Noise level of store key ``t``: ``sigma = t / 1000`` (no SD3 shift)."""
    return float(int(t)) / 1000.0


def sd3_model_timestep(t: int) -> float:
    """Value fed as ``timestep`` to ``SD3Transformer2DModel``: ``1000 * sigma`` (= ``t``)."""
    return 1000.0 * sd3_sigma(t)


def flow_add_noise(latents: torch.Tensor, noise: torch.Tensor, t: int) -> torch.Tensor:
    """``x_sigma = (1 - sigma) x0 + sigma eps`` (= ``FlowMatchEulerDiscreteScheduler.scale_noise``)."""
    s = sd3_sigma(t)
    return (1.0 - s) * latents + s * noise


def tokens_to_map(tokens: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
    """Row-major image tokens ``[B, gh*gw, C]`` -> feature map ``[B, C, gh, gw]``."""
    b, n, c = tokens.shape
    if n != gh * gw:
        raise ValueError(f"token count {n} != grid {gh}x{gw}")
    return tokens.reshape(b, gh, gw, c).permute(0, 3, 1, 2).contiguous()


def sd3_position_target(position: str) -> int:
    """``"L6"`` -> index ``5`` into ``transformer_blocks``."""
    if position not in SD3_POSITIONS:
        raise ValueError(f"unknown SD3 position {position!r}")
    return int(position[1:]) - 1


def build_empty_prompt_embeds(
    clip_l_penultimate: torch.Tensor,
    clip_g_penultimate: torch.Tensor,
    clip_l_text_embeds: torch.Tensor,
    clip_g_text_embeds: torch.Tensor,
    joint_attention_dim: int = 4096,
    t5_max_sequence_length: int = SD3_T5_MAX_SEQUENCE_LENGTH,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``StableDiffusion3Pipeline.encode_prompt`` assembly with ``text_encoder_3 = None``.

    ``clip_*_penultimate``: ``hidden_states[-2]`` ``[B, 77, 768 / 1280]``;
    ``clip_*_text_embeds``: ``CLIPTextModelWithProjection`` output 0 ``[B, 768 / 1280]``.
    Returns ``(prompt_embeds [B, 77 + t5_len, joint_dim], pooled [B, 2048])``.
    """
    clip = torch.cat([clip_l_penultimate, clip_g_penultimate], dim=-1)
    t5 = torch.zeros((clip.shape[0], t5_max_sequence_length, joint_attention_dim), device=clip.device,
                     dtype=clip.dtype)
    clip = torch.nn.functional.pad(clip, (0, t5.shape[-1] - clip.shape[-1]))
    return torch.cat([clip, t5], dim=-2), torch.cat([clip_l_text_embeds, clip_g_text_embeds], dim=-1)


class Sd3FeatureExtractor:
    """VAE-encode -> rectified-flow noise to ``sigma = t/1000`` -> one SD3 forward -> hooked image stream.

    Args:
        spec: ``SD3_SPECS["sd35_medium"]``.
        task: ``"mass"`` or ``"material"`` (same weights; recorded only).
        device: torch device string.
        autocast_dtype: transformer autocast dtype (plan: bf16; weights are loaded in bf16).
        noise_seeds: the K fixed seeds (plan: 1000..1003).
        text_dtype: dtype of the two CLIP text encoders (bf16, as the model-card pipeline usage).
    """

    def __init__(
        self,
        spec: Sd3ModelSpec,
        task: str = "mass",
        device: str = "cuda:0",
        autocast_dtype: torch.dtype | None = torch.bfloat16,
        noise_seeds: Sequence[int] = NOISE_SEEDS,
        text_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, SD3Transformer2DModel

        if task not in ("mass", "material"):
            raise ValueError(f"task must be 'mass' or 'material', got {task!r}")
        if spec.arch != "sd3":
            raise ValueError(f"Sd3FeatureExtractor needs arch 'sd3', got {spec.arch!r}")
        self.spec = spec
        self.task = task
        self.device = torch.device(device)
        self.autocast_dtype = autocast_dtype
        self.noise_seeds = tuple(int(s) for s in noise_seeds)
        self.weights_dir = Path(spec.weights_dir if task == "mass" else spec.weights_dir_material)
        self.text_dtype = text_dtype
        self.weight_dtype = torch.bfloat16

        vae = AutoencoderKL.from_pretrained(str(self.weights_dir), subfolder="vae", torch_dtype=torch.float32)
        self.vae = vae.to(self.device, dtype=torch.float32).eval().requires_grad_(False)
        self.scaling_factor = float(self.vae.config.scaling_factor)
        self.shift_factor = float(self.vae.config.shift_factor)
        self.latent_channels = int(self.vae.config.latent_channels)

        sched_cfg = FlowMatchEulerDiscreteScheduler.load_config(str(self.weights_dir), subfolder="scheduler")
        self.scheduler_info = {k: sched_cfg.get(k) for k in ("_class_name", "shift", "num_train_timesteps")}

        tr = SD3Transformer2DModel.from_pretrained(str(self.weights_dir), subfolder="transformer",
                                                   torch_dtype=self.weight_dtype)
        self.denoiser = tr.to(self.device).eval().requires_grad_(False)
        cfg = self.denoiser.config
        self.hidden_dim = int(cfg.num_attention_heads * cfg.attention_head_dim)
        self.patch_size = int(cfg.patch_size)

        self._encode_empty_prompt(int(cfg.joint_attention_dim))

        self._captured: dict[str, torch.Tensor] = {}
        self._hooks: list = []
        for pos in SD3_POSITIONS:
            block = self.denoiser.transformer_blocks[sd3_position_target(pos)]
            self._hooks.append(block.register_forward_hook(self._make_hook(pos)))
        self.num_parameters = int(sum(p.numel() for p in self.denoiser.parameters()))
        self._noise_cache: dict[tuple[int, int, int], torch.Tensor] = {}

    def _encode_empty_prompt(self, joint_attention_dim: int) -> None:
        from transformers import CLIPTextModelWithProjection, CLIPTokenizer

        wd = str(self.weights_dir)
        outs = []
        self.clip_input_ids_head = []
        for tok_sub, te_sub in (("tokenizer", "text_encoder"), ("tokenizer_2", "text_encoder_2")):
            tok = CLIPTokenizer.from_pretrained(wd, subfolder=tok_sub)
            te = CLIPTextModelWithProjection.from_pretrained(wd, subfolder=te_sub, torch_dtype=self.text_dtype)
            te = te.to(self.device).eval()
            ids = tok([EMPTY_PROMPT], padding="max_length", max_length=SD3_CLIP_MAX_LENGTH, truncation=True,
                      return_tensors="pt").input_ids.to(self.device)
            with torch.no_grad():
                o = te(ids, output_hidden_states=True)
            outs.append((o.hidden_states[-2].to(self.text_dtype), o[0].to(self.text_dtype)))
            self.clip_input_ids_head.append(ids[0, :4].tolist())
            del te, o
        self.cond_seq, self.cond_pooled = build_empty_prompt_embeds(
            outs[0][0], outs[1][0], outs[0][1], outs[1][1],
            joint_attention_dim=joint_attention_dim, t5_max_sequence_length=SD3_T5_MAX_SEQUENCE_LENGTH,
        )
        del outs
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _make_hook(self, name: str):
        def hook(_module, _inputs, output):
            self._captured[name] = output[1]
        return hook

    @property
    def positions(self) -> tuple[str, ...]:
        return self.spec.positions

    def describe(self) -> dict[str, object]:
        cfg = self.denoiser.config
        return {
            "name": self.spec.name,
            "arch": self.spec.arch,
            "repo_id": self.spec.repo_id,
            "weights_dir": str(self.weights_dir),
            "denoiser_class": type(self.denoiser).__name__,
            "num_parameters": self.num_parameters,
            "num_layers": int(cfg.num_layers),
            "dual_attention_layers": list(cfg.dual_attention_layers),
            "qk_norm": cfg.qk_norm,
            "pos_embed_max_size": int(cfg.pos_embed_max_size),
            "hidden_dim": self.hidden_dim,
            "weight_dtype": str(self.weight_dtype),
            "vae_scaling_factor": self.scaling_factor,
            "vae_shift_factor": self.shift_factor,
            "latent_channels": self.latent_channels,
            "scheduler_config": self.scheduler_info,
            "forward_process": FORWARD_PROCESS,
            "timestep_input": "1000*sigma passed as `timestep` (fp32; Timesteps scale=1), scheduler shift NOT applied",
            "noise_seeds": list(self.noise_seeds),
            "conditioning": ("empty prompt '': cat(CLIP-L, CLIP-G penultimate hidden states [77]) zero-padded to 4096 "
                             f"+ T5 placeholder zeros [{SD3_T5_MAX_SEQUENCE_LENGTH}, 4096] (text_encoder_3=None) -> "
                             f"[{SD3_CLIP_MAX_LENGTH + SD3_T5_MAX_SEQUENCE_LENGTH}, 4096]; pooled = cat(text_embeds_L, "
                             "text_embeds_G) [2048]; no CFG"),
            "text_encoder_dtype": str(self.text_dtype),
            "latent": "(VAE posterior mean - shift_factor) * scaling_factor (fp32 encode)",
            "hook": "transformer_blocks[d-1] output[1] (image-stream hidden_states; last block returns (None, hs))",
            "autocast_dtype": str(self.autocast_dtype),
            "positions": list(self.positions),
            "pixel_stride": SD3_PIXEL_STRIDE,
        }

    @torch.no_grad()
    def encode(self, images_m11: torch.Tensor) -> torch.Tensor:
        """``[B,3,H,W]`` in ``[-1,1]`` -> latents ``[B,16,H/8,W/8]`` = (mean - shift) * scale (fp32)."""
        x = images_m11.to(self.device, dtype=torch.float32)
        post = self.vae.encode(x).latent_dist
        return (post.mean - self.shift_factor) * self.scaling_factor

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Latents -> images in ``[-1, 1]`` (S0 reconstruction check)."""
        z = latents.to(self.device, torch.float32) / self.scaling_factor + self.shift_factor
        return self.vae.decode(z).sample.clamp(-1, 1)

    def noise(self, latent_chw: tuple[int, int, int]) -> torch.Tensor:
        """``[K, C, h, w]`` fixed noise (CPU generator, seed 1000+k), cached per shape."""
        key = tuple(int(v) for v in latent_chw)
        if key not in self._noise_cache:
            draws = []
            for seed in self.noise_seeds:
                g = torch.Generator(device="cpu").manual_seed(int(seed))
                draws.append(torch.randn((1,) + key, generator=g, dtype=torch.float32))
            self._noise_cache[key] = torch.cat(draws, 0).to(self.device)
        return self._noise_cache[key]

    def add_noise(self, latents: torch.Tensor, noise: torch.Tensor, t: int) -> torch.Tensor:
        """Rectified flow ``(1 - sigma) x0 + sigma eps`` with ``sigma = t/1000`` (fp32)."""
        return flow_add_noise(latents, noise, t)

    @torch.no_grad()
    def _forward(self, x_in: torch.Tensor, t: int) -> dict[str, torch.Tensor]:
        self._captured.clear()
        n, _, h_lat, w_lat = x_in.shape
        p = self.patch_size
        if h_lat % p or w_lat % p:
            raise ValueError(f"latent {h_lat}x{w_lat} not divisible by patch {p}")
        gh, gw = h_lat // p, w_lat // p
        timestep = torch.full((n,), sd3_model_timestep(t), device=self.device, dtype=torch.float32)
        ctx = (torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype)
               if self.autocast_dtype is not None else torch.autocast(device_type=self.device.type, enabled=False))
        with ctx:
            self.denoiser(
                hidden_states=x_in.to(self.weight_dtype),
                encoder_hidden_states=self.cond_seq.expand(n, -1, -1),
                pooled_projections=self.cond_pooled.expand(n, -1),
                timestep=timestep,
                return_dict=False,
            )
        out: dict[str, torch.Tensor] = {}
        for name in self.positions:
            out[name] = tokens_to_map(self._captured[name].to(torch.float32), gh, gw)
        self._captured.clear()
        return out

    @torch.no_grad()
    def features_from_latents(self, latents: torch.Tensor, timesteps: Sequence[int]) -> dict[str, torch.Tensor]:
        """``{layer_key(pos, t): [B, 1536, h/2, w/2] fp32}`` (K-seed average for t>0)."""
        b = latents.shape[0]
        k = len(self.noise_seeds)
        eps = self.noise(tuple(latents.shape[1:]))
        result: dict[str, torch.Tensor] = {}
        for t in timesteps:
            if int(t) == 0:
                feats = self._forward(latents, 0)
                for pos, f in feats.items():
                    result[layer_key(pos, 0)] = f
                continue
            x0 = latents[:, None].expand(b, k, *latents.shape[1:])
            x_t = self.add_noise(x0, eps[None].expand(b, k, *eps.shape[1:]), int(t))
            feats = self._forward(x_t.reshape(b * k, *latents.shape[1:]).contiguous(), int(t))
            for pos, f in feats.items():
                result[layer_key(pos, int(t))] = f.reshape(b, k, *f.shape[1:]).mean(1)
        return result

    @torch.no_grad()
    def extract(self, images_m11: torch.Tensor, timesteps: Sequence[int]) -> dict[str, torch.Tensor]:
        return self.features_from_latents(self.encode(images_m11), timesteps)

    def feature_dims(self) -> dict[str, int]:
        """Channel dim per position (all = transformer inner dim 1536)."""
        return {p: self.hidden_dim for p in self.positions}

    def close(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


def image_m11_from_rgb01(rgb01: np.ndarray) -> torch.Tensor:
    """Alias of :func:`diffusion_backbone.to_m11` (``[H,W,3]`` in [0,1] -> ``[1,3,H,W]`` in [-1,1])."""
    return to_m11(rgb01)
