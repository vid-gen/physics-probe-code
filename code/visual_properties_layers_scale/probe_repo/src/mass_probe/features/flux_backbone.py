"""Frozen FLUX.1-schnell feature adapter (DIFT-style) for the mass / material probes.

Plan: ``$ROOT/diffusion_encoder/plans/flux_vggt_plan_v1.0.txt`` section 1.1 (fixed
representation definition).  Public API identical to
:class:`mass_probe.features.diffusion_backbone.DiffusionFeatureExtractor`
(``encode / decode / noise / add_noise / features_from_latents / extract /
feature_dims / positions / describe / close / weights_dir / noise_seeds /
num_parameters``) so the existing mass / material drivers can use it unchanged.

Model: ``black-forest-labs/FLUX.1-schnell`` (Apache-2.0; HF repo gated, loaded from
the modelscope mirror ``AI-ModelScope/FLUX.1-schnell`` in diffusers layout).
``FluxTransformer2DModel``: 19 double-stream + 38 single-stream blocks, hidden 3072,
no guidance embedding.

Representation
--------------
``image in [-1, 1]`` -> FLUX VAE encoder (16 channels, /8, fp32) posterior **mean**
-> ``latent = (mean - shift_factor) * scaling_factor`` (as
``pipeline_flux_img2img.py`` does) -> rectified-flow forward process
``x_sigma = (1 - sigma) x0 + sigma eps`` with ``sigma = t / 1000`` (no resolution
shift; = ``FlowMatchEulerDiscreteScheduler.scale_noise``) -> 2x2 latent patchify
(``FluxPipeline._pack_latents``; token grid ``(H/16, W/16)``, ids from
``FluxPipeline._prepare_latent_image_ids``) -> **one** transformer forward with
``timestep = sigma`` (diffusers multiplies by 1000 internally), empty-prompt
conditioning (CLIP-L pooled + T5-XXL sequence of ``""``, max_sequence_length 256),
``guidance = None`` -> image-token hidden states captured by forward hooks.
For ``t > 0`` the K = 4 fixed noise draws (seed 1000 + k, CPU generator on the
latent shape ``[16, h, w]``) are averaged; ``t = 0`` is a single noiseless forward.

Layer positions (1-based depths)
    ``D7 / D13 / D19``: image-stream ``hidden_states`` returned by
    ``transformer_blocks[d - 1]`` (the blocks return ``(encoder_hidden_states,
    hidden_states)``);
    ``S13 / S26 / S38``: image tokens of ``single_transformer_blocks[d - 1]``.  In
    diffusers 0.40 the single block concatenates ``[text, image]`` on input and splits
    them again before returning ``(encoder_hidden_states, hidden_states)``, so the
    second output is exactly "the block output with the leading text tokens removed".

Every returned feature map is ``[B, 3072, H/16, W/16]`` float32.  ``diffusers`` /
``transformers`` are imported lazily (inside the extractor) so importing this module
works without them (pure helpers are unit-tested without weights).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from mass_probe.features.diffusion_backbone import (
    EMPTY_PROMPT,
    MASS_TIMESTEPS,
    MATERIAL_TIMESTEPS,
    NOISE_SEEDS,
    layer_key,
    parse_layer_key,
    psnr,
    to_m11,
)
from mass_probe.paths import MS_MODELS_DIR as _MS_DIR

__all__ = [
    "FLUX_DOUBLE_DEPTHS",
    "FLUX_PIXEL_STRIDE",
    "FLUX_POSITIONS",
    "FLUX_SINGLE_DEPTHS",
    "FLUX_SPECS",
    "FLUX_T5_MAX_SEQUENCE_LENGTH",
    "MASS_TIMESTEPS",
    "MATERIAL_TIMESTEPS",
    "NOISE_SEEDS",
    "FluxFeatureExtractor",
    "FluxModelSpec",
    "flow_add_noise",
    "flux_position_target",
    "flux_sigma",
    "latent_image_ids",
    "layer_key",
    "pack_latents",
    "parse_layer_key",
    "psnr",
    "to_m11",
    "tokens_to_map",
]

PathLike = str | Path

FLUX_DOUBLE_DEPTHS: tuple[int, ...] = (7, 13, 19)
FLUX_SINGLE_DEPTHS: tuple[int, ...] = (13, 26, 38)
FLUX_POSITIONS: tuple[str, ...] = tuple(f"D{d}" for d in FLUX_DOUBLE_DEPTHS) + tuple(f"S{d}" for d in FLUX_SINGLE_DEPTHS)
FLUX_T5_MAX_SEQUENCE_LENGTH: int = 256
FLUX_PIXEL_STRIDE: int = 16
FORWARD_PROCESS = "rectified_flow sigma=t/1000, no resolution shift"

_FLUX = f"{_MS_DIR}/AI-ModelScope--FLUX.1-schnell/snapshots/master"


@dataclass(frozen=True)
class FluxModelSpec:
    """Static description of the FLUX encoder (same attributes as ``DiffusionModelSpec``)."""

    name: str
    display: str
    arch: str
    repo_id: str
    weights_dir: str
    weights_dir_material: str
    approx_params_m: float
    fp16_variant: bool = False
    hidden_dim: int = 3072

    @property
    def positions(self) -> tuple[str, ...]:
        return FLUX_POSITIONS

    @property
    def family(self) -> str:
        return "diffusion"


FLUX_SPECS: dict[str, FluxModelSpec] = {
    "flux_schnell": FluxModelSpec(
        "flux_schnell", "flux_schnell", "flux",
        "AI-ModelScope/FLUX.1-schnell (= black-forest-labs/FLUX.1-schnell)",
        _FLUX, _FLUX, 11900.0,
    ),
}


def flux_sigma(t: int) -> float:
    """Rectified-flow noise level for the shared timestep grid: ``sigma = t / 1000``."""
    return float(int(t)) / 1000.0


def flow_add_noise(latents: torch.Tensor, noise: torch.Tensor, t: int) -> torch.Tensor:
    """``x_sigma = (1 - sigma) x0 + sigma eps`` (= ``FlowMatchEulerDiscreteScheduler.scale_noise``)."""
    s = flux_sigma(t)
    return (1.0 - s) * latents + s * noise


def pack_latents(latents: torch.Tensor) -> torch.Tensor:
    """``[B, C, h, w]`` -> ``[B, (h/2)(w/2), 4C]``; identical to ``FluxPipeline._pack_latents``."""
    b, c, h, w = latents.shape
    x = latents.view(b, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5)
    return x.reshape(b, (h // 2) * (w // 2), c * 4)


def latent_image_ids(gh: int, gw: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """``[gh*gw, 3]`` RoPE ids ``(0, row, col)``; identical to ``FluxPipeline._prepare_latent_image_ids``."""
    ids = torch.zeros(gh, gw, 3)
    ids[..., 1] = ids[..., 1] + torch.arange(gh)[:, None]
    ids[..., 2] = ids[..., 2] + torch.arange(gw)[None, :]
    return ids.reshape(gh * gw, 3).to(device=device, dtype=dtype)


def tokens_to_map(tokens: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
    """Row-major image tokens ``[B, gh*gw, C]`` -> feature map ``[B, C, gh, gw]``."""
    b, n, c = tokens.shape
    if n != gh * gw:
        raise ValueError(f"token count {n} != grid {gh}x{gw}")
    return tokens.reshape(b, gh, gw, c).permute(0, 3, 1, 2).contiguous()


def flux_position_target(position: str) -> tuple[str, int]:
    """``"D7"`` -> ``("transformer_blocks", 6)``; ``"S38"`` -> ``("single_transformer_blocks", 37)``."""
    if position not in FLUX_POSITIONS:
        raise ValueError(f"unknown FLUX position {position!r}")
    kind, depth = position[0], int(position[1:])
    return ("transformer_blocks" if kind == "D" else "single_transformer_blocks"), depth - 1


class FluxFeatureExtractor:
    """VAE-encode -> rectified-flow noise to ``sigma = t/1000`` -> one FLUX forward -> hooked image tokens.

    Args:
        spec: ``FLUX_SPECS["flux_schnell"]``.
        task: ``"mass"`` or ``"material"`` (same weights; recorded only).
        device: torch device string.
        autocast_dtype: transformer autocast dtype (plan: bf16; weights are loaded in bf16).
        noise_seeds: the K fixed seeds (plan: 1000..1003).
        text_dtype: dtype of the two text encoders (bf16, as the reference pipeline usage).
    """

    def __init__(
        self,
        spec: FluxModelSpec,
        task: str = "mass",
        device: str = "cuda:0",
        autocast_dtype: torch.dtype | None = torch.bfloat16,
        noise_seeds: Sequence[int] = NOISE_SEEDS,
        text_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, FluxTransformer2DModel

        if task not in ("mass", "material"):
            raise ValueError(f"task must be 'mass' or 'material', got {task!r}")
        if spec.arch != "flux":
            raise ValueError(f"FluxFeatureExtractor needs arch 'flux', got {spec.arch!r}")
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
        self.scheduler_info = {k: sched_cfg.get(k) for k in ("_class_name", "shift", "use_dynamic_shifting",
                                                             "num_train_timesteps")}

        self._encode_empty_prompt()

        tr = FluxTransformer2DModel.from_pretrained(str(self.weights_dir), subfolder="transformer",
                                                    torch_dtype=self.weight_dtype)
        self.denoiser = tr.to(self.device).eval().requires_grad_(False)
        cfg = self.denoiser.config
        self.hidden_dim = int(cfg.num_attention_heads * cfg.attention_head_dim)
        self.has_guidance_embeds = bool(cfg.guidance_embeds)
        self.txt_ids = torch.zeros(self.cond_seq.shape[1], 3, device=self.device, dtype=self.text_dtype)

        self._captured: dict[str, torch.Tensor] = {}
        self._hooks: list = []
        for pos in FLUX_POSITIONS:
            attr, idx = flux_position_target(pos)
            block = getattr(self.denoiser, attr)[idx]
            self._hooks.append(block.register_forward_hook(self._make_hook(pos)))
        self.num_parameters = int(sum(p.numel() for p in self.denoiser.parameters()))
        self._noise_cache: dict[tuple[int, int, int], torch.Tensor] = {}
        self._ids_cache: dict[tuple[int, int], torch.Tensor] = {}

    def _encode_empty_prompt(self) -> None:
        from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5TokenizerFast

        wd = str(self.weights_dir)
        tok = CLIPTokenizer.from_pretrained(wd, subfolder="tokenizer")
        te = CLIPTextModel.from_pretrained(wd, subfolder="text_encoder", torch_dtype=self.text_dtype)
        te = te.to(self.device).eval()
        ids = tok([EMPTY_PROMPT], padding="max_length", max_length=tok.model_max_length, truncation=True,
                  return_tensors="pt").input_ids.to(self.device)
        with torch.no_grad():
            self.cond_pooled = te(ids, output_hidden_states=False).pooler_output.to(self.text_dtype)
        del te
        tok2 = T5TokenizerFast.from_pretrained(wd, subfolder="tokenizer_2")
        te2 = T5EncoderModel.from_pretrained(wd, subfolder="text_encoder_2", torch_dtype=self.text_dtype)
        te2 = te2.to(self.device).eval()
        ids2 = tok2([EMPTY_PROMPT], padding="max_length", max_length=FLUX_T5_MAX_SEQUENCE_LENGTH, truncation=True,
                    return_tensors="pt").input_ids.to(self.device)
        with torch.no_grad():
            self.cond_seq = te2(ids2, output_hidden_states=False)[0].to(self.text_dtype)
        self.t5_input_ids_head = ids2[0, :4].tolist()
        del te2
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
            "num_single_layers": int(cfg.num_single_layers),
            "hidden_dim": self.hidden_dim,
            "guidance_embeds": self.has_guidance_embeds,
            "weight_dtype": str(self.weight_dtype),
            "vae_scaling_factor": self.scaling_factor,
            "vae_shift_factor": self.shift_factor,
            "latent_channels": self.latent_channels,
            "scheduler_config": self.scheduler_info,
            "forward_process": FORWARD_PROCESS,
            "timestep_input": "sigma = t/1000 passed as `timestep`; FluxTransformer2DModel.forward multiplies by 1000",
            "noise_seeds": list(self.noise_seeds),
            "conditioning": (f"empty prompt '': CLIP-L pooled (pooled_projections) + T5-XXL sequence "
                             f"(max_sequence_length={FLUX_T5_MAX_SEQUENCE_LENGTH}, no attention mask, as FluxPipeline); "
                             "guidance=None"),
            "text_encoder_dtype": str(self.text_dtype),
            "latent": "(VAE posterior mean - shift_factor) * scaling_factor (fp32 encode)",
            "packing": "FluxPipeline._pack_latents 2x2 -> tokens on (H/16, W/16); img_ids _prepare_latent_image_ids",
            "hook": "transformer_blocks[d-1] / single_transformer_blocks[d-1] output[1] (image tokens; text first)",
            "autocast_dtype": str(self.autocast_dtype),
            "positions": list(self.positions),
            "pixel_stride": FLUX_PIXEL_STRIDE,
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

    def _img_ids(self, gh: int, gw: int) -> torch.Tensor:
        if (gh, gw) not in self._ids_cache:
            from diffusers.pipelines.flux.pipeline_flux import FluxPipeline

            self._ids_cache[(gh, gw)] = FluxPipeline._prepare_latent_image_ids(1, gh, gw, self.device, self.text_dtype)
        return self._ids_cache[(gh, gw)]

    @torch.no_grad()
    def _forward(self, x_in: torch.Tensor, t: int) -> dict[str, torch.Tensor]:
        from diffusers.pipelines.flux.pipeline_flux import FluxPipeline

        self._captured.clear()
        n, c, h_lat, w_lat = x_in.shape
        if h_lat % 2 or w_lat % 2:
            raise ValueError(f"latent {h_lat}x{w_lat} not divisible by 2 (FLUX 2x2 packing)")
        gh, gw = h_lat // 2, w_lat // 2
        packed = FluxPipeline._pack_latents(x_in, n, c, h_lat, w_lat)
        sigma = torch.full((n,), flux_sigma(t), device=self.device, dtype=torch.float32)
        ctx = (torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype)
               if self.autocast_dtype is not None else torch.autocast(device_type=self.device.type, enabled=False))
        with ctx:
            self.denoiser(
                hidden_states=packed,
                encoder_hidden_states=self.cond_seq.expand(n, -1, -1),
                pooled_projections=self.cond_pooled.expand(n, -1),
                timestep=sigma,
                img_ids=self._img_ids(gh, gw),
                txt_ids=self.txt_ids,
                guidance=None,
                return_dict=False,
            )
        out: dict[str, torch.Tensor] = {}
        for name in self.positions:
            out[name] = tokens_to_map(self._captured[name].to(torch.float32), gh, gw)
        self._captured.clear()
        return out

    @torch.no_grad()
    def features_from_latents(self, latents: torch.Tensor, timesteps: Sequence[int]) -> dict[str, torch.Tensor]:
        """``{layer_key(pos, t): [B, 3072, h/2, w/2] fp32}`` (K-seed average for t>0)."""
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
        """Channel dim per position (all = transformer inner dim 3072)."""
        return {p: self.hidden_dim for p in self.positions}

    def close(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


def image_m11_from_rgb01(rgb01: np.ndarray) -> torch.Tensor:
    """Alias of :func:`diffusion_backbone.to_m11` (``[H,W,3]`` in [0,1] -> ``[1,3,H,W]`` in [-1,1])."""
    return to_m11(rgb01)

