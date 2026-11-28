"""Frozen image-diffusion feature adapter (DIFT-style) for the mass / material probes.

Plan: ``/scratch/<user_id>/diffusion_encoder/plans/diffusion_mass_material_probe_plan.txt``
section 1 (representation definition, fixed).

Three <=1B image diffusion models are exposed behind one interface:

* ``sd15_unet`` -- Stable Diffusion 1.5 UNet (860M), text-conditioned on the
  empty prompt ``""`` (CLIP ViT-L/14 text embedding, no CFG, single forward);
* ``sd21_unet`` -- Stable Diffusion 2.1-base UNet (865M, 512 base), same recipe
  (OpenCLIP-H text embedding of ``""``);
* ``dit_xl2``   -- DiT-XL/2 (675M), ImageNet class-conditional, conditioned on
  the null class ``1000``.  Two checkpoints: ``DiT-XL-2-256`` for the mass task
  (256 input) and ``DiT-XL-2-512`` for the material task (512 input).

Representation (DIFT recipe)
----------------------------
``image in [-1, 1]`` -> VAE encoder (posterior **mean**, fp32) ``* scaling_factor``
-> DDPM forward ``x_t = sqrt(abar_t) x_0 + sqrt(1 - abar_t) eps`` with the model's
own scheduler betas (``DDPMScheduler.from_config`` of the shipped scheduler
config) -> **one** denoiser forward at timestep ``t`` under bf16 autocast ->
intermediate feature maps captured by forward hooks.  For ``t > 0`` the feature
maps are averaged over ``K = 4`` fixed noise draws (``seed = 1000 + k``; the
noise is drawn on CPU per latent shape, so it is identical across images and
runs); ``t = 0`` is a single noiseless forward (timestep input 0).

Layer positions
    UNet: ``down3`` (last down block output), ``mid`` (mid block), ``up0..up3``
    (each up block's output, i.e. after its upsampler).  DiT: block outputs at
    1-based depths 7 / 14 / 21 / 28 -> ``L7 / L14 / L21 / L28``.

Every returned feature map is ``[B, C, h, w]`` float32 on the extractor's device;
pooling (mask weighting) is done by the callers with the shared
:mod:`mass_probe.features.mask_pooling` helpers, exactly like every other backbone.

``diffusers`` is imported lazily (inside :class:`DiffusionFeatureExtractor`) so
that importing this module -- and therefore :mod:`backbone_adapter`, which
re-exports it -- keeps working in the ``dino`` venv that has no ``diffusers``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

__all__ = [
    "DIFFUSION_SPECS",
    "DiffusionModelSpec",
    "DiffusionFeatureExtractor",
    "MASS_TIMESTEPS",
    "MATERIAL_TIMESTEPS",
    "NOISE_SEEDS",
    "UNET_POSITIONS",
    "DIT_POSITIONS",
    "DIT_BLOCK_DEPTHS",
    "layer_key",
    "parse_layer_key",
    "unet_material_size",
    "dit_square_crop_box",
    "psnr",
]

PathLike = Union[str, Path]

MASS_TIMESTEPS: Tuple[int, ...] = (0, 50, 100, 200, 400)
MATERIAL_TIMESTEPS: Tuple[int, ...] = (50, 100, 200)
NOISE_SEEDS: Tuple[int, ...] = (1000, 1001, 1002, 1003)
UNET_POSITIONS: Tuple[str, ...] = ("down3", "mid", "up0", "up1", "up2", "up3")
DIT_BLOCK_DEPTHS: Tuple[int, ...] = (7, 14, 21, 28)
DIT_POSITIONS: Tuple[str, ...] = tuple(f"L{d}" for d in DIT_BLOCK_DEPTHS)
DIT_NULL_CLASS: int = 1000
EMPTY_PROMPT: str = ""

from mass_probe.paths import HF_HUB_DIR as _HF_DIR
from mass_probe.paths import MS_MODELS_DIR as _MS_DIR
from mass_probe.paths import hf_snapshot as _hf_snapshot

_HF = str(_HF_DIR)
_MS = str(_MS_DIR)


@dataclass(frozen=True)
class DiffusionModelSpec:
    """Static description of one diffusion encoder.

    Attributes:
        name: store / results folder name (``sd15_unet`` ...).
        display: human-facing name for the leaderboards.
        arch: ``"unet"`` or ``"dit"``.
        repo_id: source repository (HF or modelscope).
        weights_dir: local snapshot used for the **mass** task (256 input).
        weights_dir_material: local snapshot used for the **material** task
            (identical to ``weights_dir`` for the UNets; DiT-XL-2-512 for DiT).
        approx_params_m: denoiser parameter count (millions), for the leaderboards.
        fp16_variant: load the ``*.fp16.safetensors`` variant (SD) instead of the
            default weights file (DiT ships fp32 ``.bin`` only).
    """

    name: str
    display: str
    arch: str
    repo_id: str
    weights_dir: str
    weights_dir_material: str
    approx_params_m: float
    fp16_variant: bool = False

    @property
    def positions(self) -> Tuple[str, ...]:
        return UNET_POSITIONS if self.arch == "unet" else DIT_POSITIONS

    @property
    def family(self) -> str:
        return "diffusion"


_SD15 = _hf_snapshot("models--stable-diffusion-v1-5--stable-diffusion-v1-5", "451f4fe16113bff5a5d2269ed5ad43b0592e9a14")
_SD21 = f"{_MS}/AI-ModelScope--stable-diffusion-2-1-base/snapshots/master"
_DIT256 = _hf_snapshot("models--facebook--DiT-XL-2-256", "eab87f77abd5aef071a632f08807fbaab0b704d0")
_DIT512 = _hf_snapshot("models--facebook--DiT-XL-2-512", "101a3d462b22d64c4afdd4d0c8c59a2c0b961b99")

DIFFUSION_SPECS: Dict[str, DiffusionModelSpec] = {
    "sd15_unet": DiffusionModelSpec(
        "sd15_unet", "sd15_unet", "unet", "stable-diffusion-v1-5/stable-diffusion-v1-5",
        _SD15, _SD15, 859.5, fp16_variant=True,
    ),
    "sd21_unet": DiffusionModelSpec(
        "sd21_unet", "sd21_unet", "unet", "AI-ModelScope/stable-diffusion-2-1-base (= stabilityai/stable-diffusion-2-1-base)",
        _SD21, _SD21, 865.9, fp16_variant=True,
    ),
    "dit_xl2": DiffusionModelSpec(
        "dit_xl2", "dit_xl2", "dit", "facebook/DiT-XL-2-256 (mass) + facebook/DiT-XL-2-512 (material)",
        _DIT256, _DIT512, 675.1, fp16_variant=False,
    ),
}


def layer_key(position: str, t: int) -> str:
    """Store layer name for ``(position, timestep)``: ``"up1_t50"`` / ``"L14_t0"``."""
    return f"{position}_t{int(t)}"


def parse_layer_key(key: str) -> Tuple[str, int]:
    """Inverse of :func:`layer_key`."""
    pos, _, t = key.rpartition("_t")
    if not pos or not t.isdigit():
        raise ValueError(f"not a diffusion layer key: {key!r}")
    return pos, int(t)


def unet_material_size(height: int, width: int, short_side: int = 512, long_side_max: int = 1024,
                       multiple: int = 64) -> Tuple[int, int]:
    """Material-task input size for the UNets: short side 512, long side <= 1024.

    Same rule as :func:`mass_probe.material_pair.features.compute_target_size`
    (the DINOv3 material geometry) but with sides rounded to a multiple of 64
    (a multiple of 8 as the plan requires): the latent (``/8``) is then divisible
    by 8, so every UNet level (latent ``/1, /2, /4, /8``) is an exact integer grid
    that tiles the pixel mask without overlap.
    """
    from mass_probe.material_pair.features import compute_target_size

    return compute_target_size(height, width, short_side, long_side_max, multiple)


def dit_square_crop_box(height: int, width: int, centroid_yx: Optional[Tuple[float, float]]) -> Tuple[int, int, int]:
    """Square crop ``(y0, x0, side)`` of side ``min(H, W)`` containing the mask centroid.

    The window along the long axis is centred on the mask centroid and clamped to
    the image (so it always contains the centroid); along the short axis it spans
    the full side.  With no centroid (empty mask) the plain centre crop is used.
    """
    side = int(min(height, width))
    if centroid_yx is None:
        cy, cx = (height - 1) / 2.0, (width - 1) / 2.0
    else:
        cy, cx = float(centroid_yx[0]), float(centroid_yx[1])
    y0 = int(round(cy - side / 2.0))
    x0 = int(round(cx - side / 2.0))
    y0 = min(max(y0, 0), height - side)
    x0 = min(max(x0, 0), width - side)
    return y0, x0, side


def psnr(a: torch.Tensor, b: torch.Tensor, data_range: float = 2.0) -> float:
    """PSNR (dB) between two images in ``[-1, 1]`` (``data_range = 2``)."""
    mse = float(torch.mean((a.float() - b.float()) ** 2).item())
    if mse <= 0:
        return float("inf")
    return 10.0 * math.log10(data_range**2 / mse)


class DiffusionFeatureExtractor:
    """VAE-encode -> noise to ``t`` -> one denoiser forward -> hooked feature maps.

    Args:
        spec: one of :data:`DIFFUSION_SPECS`.
        task: ``"mass"`` (256 checkpoint for DiT) or ``"material"`` (512 for DiT).
        device: torch device string.
        autocast_dtype: denoiser autocast dtype (plan: bf16); ``None`` = fp32.
        noise_seeds: the K fixed seeds (plan: 1000..1003).
    """

    def __init__(
        self,
        spec: DiffusionModelSpec,
        task: str = "mass",
        device: str = "cuda:0",
        autocast_dtype: Optional[torch.dtype] = torch.bfloat16,
        noise_seeds: Sequence[int] = NOISE_SEEDS,
    ) -> None:
        from diffusers import AutoencoderKL, DDPMScheduler

        if task not in ("mass", "material"):
            raise ValueError(f"task must be 'mass' or 'material', got {task!r}")
        self.spec = spec
        self.task = task
        self.device = torch.device(device)
        self.autocast_dtype = autocast_dtype
        self.noise_seeds = tuple(int(s) for s in noise_seeds)
        self.weights_dir = Path(spec.weights_dir if task == "mass" else spec.weights_dir_material)
        variant = "fp16" if spec.fp16_variant else None

        vae = AutoencoderKL.from_pretrained(str(self.weights_dir), subfolder="vae", variant=variant)
        self.vae = vae.to(self.device, dtype=torch.float32).eval().requires_grad_(False)
        self.scaling_factor = float(self.vae.config.scaling_factor)

        sched_cfg = DDPMScheduler.load_config(str(self.weights_dir), subfolder="scheduler")
        self.scheduler_class = str(sched_cfg.get("_class_name"))
        self.scheduler = DDPMScheduler.from_config(sched_cfg)
        self.alphas_cumprod = self.scheduler.alphas_cumprod.to(torch.float64)
        self.beta_schedule = (self.scheduler.config.beta_schedule, float(self.scheduler.config.beta_start),
                              float(self.scheduler.config.beta_end))

        self._captured: Dict[str, torch.Tensor] = {}
        self._hooks: List = []
        if spec.arch == "unet":
            self._init_unet(variant)
        elif spec.arch == "dit":
            self._init_dit()
        else:
            raise ValueError(f"unknown arch {spec.arch!r}")
        self.num_parameters = int(sum(p.numel() for p in self.denoiser.parameters()))
        self._noise_cache: Dict[Tuple[int, int, int], torch.Tensor] = {}

    def _init_unet(self, variant: Optional[str]) -> None:
        from diffusers import UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer

        unet = UNet2DConditionModel.from_pretrained(str(self.weights_dir), subfolder="unet", variant=variant)
        self.denoiser = unet.to(self.device, dtype=torch.float32).eval().requires_grad_(False)
        tok = CLIPTokenizer.from_pretrained(str(self.weights_dir), subfolder="tokenizer")
        te = CLIPTextModel.from_pretrained(str(self.weights_dir), subfolder="text_encoder", variant=variant)
        te = te.to(self.device, dtype=torch.float32).eval()
        ids = tok([EMPTY_PROMPT], padding="max_length", max_length=tok.model_max_length, truncation=True,
                  return_tensors="pt").input_ids.to(self.device)
        with torch.no_grad():
            self.cond = te(ids)[0].to(torch.float32)
        del te
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        targets = {
            "down3": self.denoiser.down_blocks[3],
            "mid": self.denoiser.mid_block,
            "up0": self.denoiser.up_blocks[0],
            "up1": self.denoiser.up_blocks[1],
            "up2": self.denoiser.up_blocks[2],
            "up3": self.denoiser.up_blocks[3],
        }
        for name, module in targets.items():
            self._hooks.append(module.register_forward_hook(self._make_hook(name, tokens=False)))

    def _init_dit(self) -> None:
        from diffusers import DiTTransformer2DModel

        dit = DiTTransformer2DModel.from_pretrained(str(self.weights_dir), subfolder="transformer")
        self.denoiser = dit.to(self.device, dtype=torch.float32).eval().requires_grad_(False)
        self.patch_size = int(self.denoiser.config.patch_size)
        self.cond = None
        for depth in DIT_BLOCK_DEPTHS:
            block = self.denoiser.transformer_blocks[depth - 1]
            self._hooks.append(block.register_forward_hook(self._make_hook(f"L{depth}", tokens=True)))

    def _make_hook(self, name: str, tokens: bool):
        def hook(_module, _inputs, output):
            out = output[0] if isinstance(output, (tuple, list)) else output
            self._captured[name] = out
        return hook

    @property
    def positions(self) -> Tuple[str, ...]:
        return self.spec.positions

    def describe(self) -> Dict[str, object]:
        cfg = self.denoiser.config
        return {
            "name": self.spec.name,
            "arch": self.spec.arch,
            "repo_id": self.spec.repo_id,
            "weights_dir": str(self.weights_dir),
            "denoiser_class": type(self.denoiser).__name__,
            "num_parameters": self.num_parameters,
            "vae_scaling_factor": self.scaling_factor,
            "scheduler_config_class": self.scheduler_class,
            "forward_process": "DDPM q(x_t|x_0) via DDPMScheduler.from_config(model scheduler config)",
            "beta_schedule": list(self.beta_schedule),
            "noise_seeds": list(self.noise_seeds),
            "conditioning": ("empty-prompt CLIP text embedding (no CFG)" if self.spec.arch == "unet"
                             else f"null class label {DIT_NULL_CLASS}"),
            "latent": "VAE posterior mean * scaling_factor (fp32 encode)",
            "autocast_dtype": str(self.autocast_dtype),
            "positions": list(self.positions),
            "sample_size": int(getattr(cfg, "sample_size", 0) or 0),
        }

    @torch.no_grad()
    def encode(self, images_m11: torch.Tensor) -> torch.Tensor:
        """``[B,3,H,W]`` in ``[-1,1]`` -> scaled latents ``[B,4,H/8,W/8]`` (fp32)."""
        x = images_m11.to(self.device, dtype=torch.float32)
        post = self.vae.encode(x).latent_dist
        return post.mean * self.scaling_factor

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Scaled latents -> images in ``[-1, 1]`` (for the S0 reconstruction check)."""
        return self.vae.decode(latents.to(self.device, torch.float32) / self.scaling_factor).sample.clamp(-1, 1)

    def noise(self, latent_chw: Tuple[int, int, int]) -> torch.Tensor:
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
        """DDPM forward ``sqrt(abar_t) x0 + sqrt(1-abar_t) eps`` (fp32)."""
        abar = float(self.alphas_cumprod[int(t)])
        return math.sqrt(abar) * latents + math.sqrt(1.0 - abar) * noise

    @torch.no_grad()
    def _forward(self, x_in: torch.Tensor, t: int) -> Dict[str, torch.Tensor]:
        self._captured.clear()
        n = x_in.shape[0]
        tt = torch.full((n,), int(t), device=self.device, dtype=torch.long)
        ctx = (torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype)
               if self.autocast_dtype is not None else torch.autocast(device_type=self.device.type, enabled=False))
        with ctx:
            if self.spec.arch == "unet":
                cond = self.cond.expand(n, -1, -1)
                self.denoiser(x_in, tt, encoder_hidden_states=cond, return_dict=False)
            else:
                labels = torch.full((n,), DIT_NULL_CLASS, device=self.device, dtype=torch.long)
                self.denoiser(x_in, timestep=tt, class_labels=labels, return_dict=False)
        h_lat, w_lat = x_in.shape[-2], x_in.shape[-1]
        out: Dict[str, torch.Tensor] = {}
        for name in self.positions:
            f = self._captured[name].to(torch.float32)
            if self.spec.arch == "dit":
                gh, gw = h_lat // self.patch_size, w_lat // self.patch_size
                f = f.reshape(n, gh, gw, f.shape[-1]).permute(0, 3, 1, 2).contiguous()
            out[name] = f
        self._captured.clear()
        return out

    @torch.no_grad()
    def features_from_latents(self, latents: torch.Tensor, timesteps: Sequence[int]) -> Dict[str, torch.Tensor]:
        """``{layer_key(pos, t): [B, C, h, w] fp32}`` (K-seed average for t>0)."""
        b = latents.shape[0]
        k = len(self.noise_seeds)
        eps = self.noise(tuple(latents.shape[1:]))
        result: Dict[str, torch.Tensor] = {}
        for t in timesteps:
            if int(t) == 0:
                feats = self._forward(latents, 0)
                for pos, f in feats.items():
                    result[layer_key(pos, 0)] = f
                continue
            x0 = latents[:, None].expand(b, k, *latents.shape[1:])
            x_t = self.add_noise(x0, eps[None].expand(b, k, *eps.shape[1:]), int(t))
            feats = self._forward(x_t.reshape(b * k, *latents.shape[1:]), int(t))
            for pos, f in feats.items():
                result[layer_key(pos, int(t))] = f.reshape(b, k, *f.shape[1:]).mean(1)
        return result

    @torch.no_grad()
    def extract(self, images_m11: torch.Tensor, timesteps: Sequence[int]) -> Dict[str, torch.Tensor]:
        return self.features_from_latents(self.encode(images_m11), timesteps)

    def feature_dims(self) -> Dict[str, int]:
        """Channel dim per position (UNet: from block configs; DiT: inner dim)."""
        if self.spec.arch == "dit":
            d = int(self.denoiser.config.num_attention_heads * self.denoiser.config.attention_head_dim)
            return {p: d for p in self.positions}
        boc = list(self.denoiser.config.block_out_channels)
        rev = boc[::-1]
        return {"down3": boc[-1], "mid": boc[-1], "up0": rev[0], "up1": rev[1], "up2": rev[2], "up3": rev[3]}

    def close(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


def to_m11(rgb01: np.ndarray) -> torch.Tensor:
    """``[H,W,3]`` float in ``[0,1]`` -> ``[1,3,H,W]`` in ``[-1,1]``."""
    t = torch.from_numpy(np.ascontiguousarray(rgb01, dtype=np.float32)).permute(2, 0, 1)[None]
    return t * 2.0 - 1.0
