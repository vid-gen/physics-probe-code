"""Frozen SiT-XL/2 and SiT-XL/2 + REPA feature adapter (DIFT-style) for the mass / material probes.

Plan: ``$ROOT/diffusion_encoder/plans/flow_plan_v1.0.txt`` sections 1 / 1.1 (fixed
representation definition).  Public API identical to
:class:`mass_probe.features.diffusion_backbone.DiffusionFeatureExtractor`
(``encode / decode / noise / add_noise / features_from_latents / extract /
feature_dims / positions / describe / close / weights_dir / noise_seeds /
num_parameters``) so the accepted mass / material drivers use it unchanged.

Models (both 256x256 ImageNet, class-conditional, DiT-XL/2-isomorphic backbone,
28 blocks x 1152, patch 2 on the 32x32x4 SD-VAE latent -> 16x16 tokens):

* ``sit_xl2``      -- SiT-XL/2 (7M iter), ``willisma/SiT`` ``models.py`` (vendored verbatim in
  :mod:`mass_probe.third_party.sit.sit_models`), checkpoint ``SiT-XL-2-256.pt`` (modelscope mirror).
* ``sit_xl2_repa`` -- SiT-XL/2 + REPA (4M iter), ``sihyun-yu/REPA`` ``models/sit.py`` (vendored
  verbatim in :mod:`mass_probe.third_party.sit.repa_sit`), checkpoint ``last.pt`` (Dropbox link of
  REPA ``utils.py``); has an MLP projector after block 8 (``projectors[0]``, 1152 -> 2048 -> 2048 -> 768)
  trained to match DINOv2-B patch tokens.
* ``sit_xl2_repa_p8`` -- the same REPA network, but the only position is ``P8`` = projector output
  (768-d).  Separate sub-store; never part of the main-table selection (plan 1.1).

Representation
--------------
``image in [-1, 1]`` -> SD-VAE (``stabilityai/sd-vae-ft-mse``) encoder posterior **mean** (fp32)
``* 0.18215`` -> flow-matching forward process ``x_sigma = (1 - sigma) x0 + sigma eps`` with the
DiT-equal-SNR grid ``sigma = t / 1000`` for the key names ``t in {0, 150, 255, 420, 671}`` (mass) /
``{150, 255, 420}`` (material) -> **one** denoiser forward per noise draw with the null class 1000
under bf16 autocast (fp32 weights) -> block outputs captured by forward hooks.  ``t > 0``: average
over K = 4 fixed noise draws (seed 1000 + k, CPU generator on the latent shape); ``t = 0``: single
noiseless forward.

Time fed to the network (read from source; cited with line numbers in the E-1 log):
    SiT  ``t_model = 1 - sigma``  (transport/path.py ICPlan alpha_t = t, sigma_t = 1 - t; t = 1 is clean data)
    REPA ``t_model = sigma``      (loss.py SILoss.interpolant alpha_t = 1 - t, sigma_t = t; t = 0 is clean data)
    Both ``t_embedder`` take the raw ``t`` in ``[0, 1]`` (no x1000).

Positions: ``L4 / L8 / L14 / L21 / L28`` = output of ``blocks[d - 1]`` (``[N, 256, 1152]``, row-major
tokens from timm ``PatchEmbed`` ``flatten(2).transpose(1, 2)``) -> ``[N, 1152, 16, 16]``;
``P8`` = output of ``projectors[0]`` (``[N * 256, 768]`` reshaped to ``[N, 768, 16, 16]``).

``pos_embed`` is a fixed 16x16 sin-cos buffer (``nn.Parameter(1, 256, 1152)``, requires_grad False)
added as ``x_embedder(x) + pos_embed`` and timm ``PatchEmbed`` asserts a 32x32 latent
(``strict_img_size``).  Protocol decision: the material task keeps DiT's geometry
(512 square crop, same crop box as ``dit_xl2``, latent 64x64 -> 32x32 tokens) and the 16x16 pos_embed
is resampled **bicubically** to 32x32 (``timm.layers.resample_abs_pos_embed``, the usual ViT practice;
``"pos_embed": "sincos16_interp_bicubic_32"``) with ``strict_img_size`` switched off; weights unchanged.
The pos_embed is chosen per forward from the latent grid, so 256 inputs (mass) use the native buffer.

Also here: :class:`DitDepthsFeatureExtractor` -- the accepted DiT-XL/2 extractor with hooks on extra
block depths (plan 1.1 "dit_xl2 L4/L8 back-fill"), used for ``dit_xl2`` mass L4/L8 sub-stores and the
``dit_xl2_l4l8`` material store.
"""

from __future__ import annotations

import importlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from mass_probe.features.diffusion_backbone import (
    DIFFUSION_SPECS,
    NOISE_SEEDS,
    DiffusionFeatureExtractor,
    layer_key,
    parse_layer_key,
    psnr,
    to_m11,
)
from mass_probe.paths import MS_MODELS_DIR as _MS_DIR
from mass_probe.paths import PROJECT_ROOT as _ROOT
from mass_probe.paths import hf_snapshot as _hf_snapshot

__all__ = [
    "DIT_EXTRA_SPECS",
    "SIT_BLOCK_DEPTHS",
    "SIT_LATENT_SCALE",
    "SIT_MASS_TIMESTEPS",
    "SIT_MATERIAL_SIZE",
    "SIT_MATERIAL_TIMESTEPS",
    "SIT_NATIVE_GRID",
    "SIT_NULL_CLASS",
    "SIT_POSITIONS",
    "SIT_SPECS",
    "DitDepthsFeatureExtractor",
    "DitDepthsSpec",
    "SitFeatureExtractor",
    "SitModelSpec",
    "flow_add_noise_sigma",
    "layer_key",
    "parse_layer_key",
    "pos_embed_for_grid",
    "psnr",
    "sigma_from_key_t",
    "sit_position_target",
    "t_model_from_sigma",
    "to_m11",
    "tokens_to_map",
]

SIT_BLOCK_DEPTHS: tuple[int, ...] = (4, 8, 14, 21, 28)
SIT_POSITIONS: tuple[str, ...] = tuple(f"L{d}" for d in SIT_BLOCK_DEPTHS)
REPA_P8: str = "P8"
SIT_MASS_TIMESTEPS: tuple[int, ...] = (0, 150, 255, 420, 671)
SIT_MATERIAL_TIMESTEPS: tuple[int, ...] = (150, 255, 420)
SIT_NULL_CLASS: int = 1000
SIT_LATENT_SCALE: float = 0.18215
SIT_INPUT_SIZE: int = 256
SIT_MATERIAL_SIZE: int = 512
SIT_NATIVE_GRID: tuple[int, int] = (16, 16)
POS_EMBED_NATIVE = "sincos16_native"
POS_EMBED_INTERP = "sincos16_interp_bicubic_{h}"
SIT_HIDDEN: int = 1152
REPA_Z_DIM: int = 768
FORWARD_PROCESS = "flow matching x_sigma = (1 - sigma) x0 + sigma eps, sigma = t/1000 (DiT equal-SNR grid)"

_SIT_CKPT = f"{_MS_DIR}/AI-ModelScope--SiT-XL-2-256/snapshots/master/SiT-XL-2-256.pt"
_REPA_CKPT = f"{_ROOT}/cache/hf/misc/repa/last.pt"
_VAE_MSE = _hf_snapshot("models--stabilityai--sd-vae-ft-mse", "31f26fdeee1355a5c34592e401dd41e45d25a493")


@dataclass(frozen=True)
class SitModelSpec:
    """Static description of one SiT-family encoder (same attributes as ``DiffusionModelSpec``).

    Attributes:
        variant: ``"sit"`` (t_model = 1 - sigma, learn_sigma output) or ``"repa"`` (t_model = sigma, projector).
        position_names: hooked positions (``L*`` block outputs and / or ``P8``).
        vae_dir: SD-VAE snapshot (diffusers layout).
        material_size: square side of the material crop (= DiT 512; the driver uses DIT_MATERIAL_SIZE).
    """

    name: str
    display: str
    arch: str
    repo_id: str
    weights_dir: str
    weights_dir_material: str
    approx_params_m: float
    variant: str = "sit"
    position_names: tuple[str, ...] = SIT_POSITIONS
    vae_dir: str = _VAE_MSE
    material_size: int = SIT_MATERIAL_SIZE
    fp16_variant: bool = False

    @property
    def positions(self) -> tuple[str, ...]:
        return self.position_names

    @property
    def family(self) -> str:
        return "diffusion"


SIT_SPECS: dict[str, SitModelSpec] = {
    "sit_xl2": SitModelSpec(
        "sit_xl2", "sit_xl2", "sit", "AI-ModelScope/SiT-XL-2-256 (= nyu-visionx SiT-XL-2-256.pt, willisma/SiT)",
        _SIT_CKPT, _SIT_CKPT, 675.1, variant="sit",
    ),
    "sit_xl2_repa": SitModelSpec(
        "sit_xl2_repa", "sit_xl2_repa", "sit", "sihyun-yu/REPA last.pt (SiT-XL/2 + REPA, 4M iter; Dropbox)",
        _REPA_CKPT, _REPA_CKPT, 675.1, variant="repa",
    ),
    "sit_xl2_repa_p8": SitModelSpec(
        "sit_xl2_repa_p8", "sit_xl2_repa_p8", "sit_p8",
        "sihyun-yu/REPA last.pt projector after block 8 (DINOv2-B alignment head)",
        _REPA_CKPT, _REPA_CKPT, 675.1, variant="repa", position_names=(REPA_P8,),
    ),
}


@dataclass(frozen=True)
class DitDepthsSpec:
    """DiT-XL/2 with hooks on extra block depths (plan 1.1 back-fill); weights = ``DIFFUSION_SPECS[base]``."""

    name: str
    base: str
    depths: tuple[int, ...]
    arch: str = "dit_extra"
    display: str = ""

    @property
    def base_spec(self):
        return DIFFUSION_SPECS[self.base]

    @property
    def positions(self) -> tuple[str, ...]:
        return tuple(f"L{d}" for d in self.depths)

    @property
    def repo_id(self) -> str:
        return self.base_spec.repo_id

    @property
    def weights_dir(self) -> str:
        return self.base_spec.weights_dir

    @property
    def weights_dir_material(self) -> str:
        return self.base_spec.weights_dir_material

    @property
    def approx_params_m(self) -> float:
        return self.base_spec.approx_params_m

    @property
    def family(self) -> str:
        return "diffusion"


DIT_EXTRA_SPECS: dict[str, DitDepthsSpec] = {
    "dit_xl2_l4l8_mass": DitDepthsSpec("dit_xl2", "dit_xl2", (4, 8), display="dit_xl2"),
    "dit_xl2_l4l8": DitDepthsSpec("dit_xl2_l4l8", "dit_xl2", (4, 7, 8, 14, 21, 28), display="dit_xl2_l4l8"),
}


def sigma_from_key_t(t: int) -> float:
    """Key integer -> noise level: ``"L8_t255"`` has ``sigma = 0.255``."""
    return float(int(t)) / 1000.0


def t_model_from_sigma(variant: str, sigma: float) -> float:
    """Time fed to the network: SiT ``1 - sigma`` (t = 1 clean), REPA ``sigma`` (t = 0 clean)."""
    if variant == "sit":
        return 1.0 - float(sigma)
    if variant == "repa":
        return float(sigma)
    raise ValueError(f"unknown SiT variant {variant!r}")


def flow_add_noise_sigma(latents: torch.Tensor, noise: torch.Tensor, sigma: float) -> torch.Tensor:
    """``x_sigma = (1 - sigma) x0 + sigma eps`` (= SiT ``t x1 + (1-t) x0`` with t = 1 - sigma = REPA interpolant)."""
    s = float(sigma)
    return (1.0 - s) * latents + s * noise


def tokens_to_map(tokens: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
    """Row-major tokens ``[B, gh*gw, C]`` -> ``[B, C, gh, gw]`` (timm PatchEmbed order)."""
    b, n, c = tokens.shape
    if n != gh * gw:
        raise ValueError(f"token count {n} != grid {gh}x{gw}")
    return tokens.reshape(b, gh, gw, c).permute(0, 3, 1, 2).contiguous()


def sit_position_target(position: str) -> tuple[str, int]:
    """``"L8"`` -> ``("blocks", 7)``; ``"P8"`` -> ``("projectors", 0)``."""
    if position == REPA_P8:
        return "projectors", 0
    if position.startswith("L") and position[1:].isdigit() and 1 <= int(position[1:]) <= 28:
        return "blocks", int(position[1:]) - 1
    raise ValueError(f"unknown SiT position {position!r}")


def pos_embed_for_grid(pos_embed: torch.Tensor, grid_hw: tuple[int, int],
                       native: tuple[int, int] = SIT_NATIVE_GRID) -> torch.Tensor:
    """``[1, 16*16, D]`` fixed sin-cos -> ``[1, gh*gw, D]`` (bicubic, ``timm.layers.resample_abs_pos_embed``).

    Identity for the native 16x16 grid.  Row-major (h, w) token layout as timm ``PatchEmbed``.
    """
    if tuple(grid_hw) == tuple(native):
        return pos_embed
    from timm.layers import resample_abs_pos_embed

    return resample_abs_pos_embed(pos_embed, new_size=[int(grid_hw[0]), int(grid_hw[1])], old_size=list(native),
                                  num_prefix_tokens=0, interpolation="bicubic", antialias=True)


def load_sit_state_dict(path: str | Path) -> dict:
    """Load a SiT / REPA checkpoint like the official code (SiT download.py find_model; REPA utils.download_model)."""
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "ema" in ckpt:
        ckpt = ckpt["ema"]
    return ckpt


def build_sit_network(variant: str) -> torch.nn.Module:
    """Construct the vendored network with the official 256 / XL-2 hyper-parameters (weights not loaded)."""
    if variant == "sit":
        mod = importlib.import_module("mass_probe.third_party.sit.sit_models")
        return mod.SiT_XL_2(input_size=SIT_INPUT_SIZE // 8, num_classes=1000)
    if variant == "repa":
        mod = importlib.import_module("mass_probe.third_party.sit.repa_sit")
        return mod.SiT_XL_2(input_size=SIT_INPUT_SIZE // 8, num_classes=1000, use_cfg=True, z_dims=[REPA_Z_DIM],
                            encoder_depth=8, fused_attn=True, qk_norm=False)
    raise ValueError(f"unknown SiT variant {variant!r}")


class SitFeatureExtractor:
    """VAE-encode -> flow-matching noise to sigma -> one SiT / REPA forward -> hooked block / projector tokens.

    Args:
        spec: one of :data:`SIT_SPECS`.
        task: ``"mass"`` or ``"material"`` (same 256 weights; recorded only).
        device: torch device string.
        autocast_dtype: denoiser autocast dtype (plan: bf16; weights stay fp32).
        noise_seeds: the K fixed seeds (plan: 1000..1003).
        positions: optional override of the hooked positions (e.g. ``L4..L28 + P8`` in one pass).
    """

    def __init__(
        self,
        spec: SitModelSpec,
        task: str = "mass",
        device: str = "cuda:0",
        autocast_dtype: torch.dtype | None = torch.bfloat16,
        noise_seeds: Sequence[int] = NOISE_SEEDS,
        positions: Sequence[str] | None = None,
    ) -> None:
        from diffusers import AutoencoderKL

        if task not in ("mass", "material"):
            raise ValueError(f"task must be 'mass' or 'material', got {task!r}")
        if spec.arch not in ("sit", "sit_p8"):
            raise ValueError(f"SitFeatureExtractor needs arch 'sit'/'sit_p8', got {spec.arch!r}")
        self.spec = spec
        self.task = task
        self.variant = spec.variant
        self.device = torch.device(device)
        self.autocast_dtype = autocast_dtype
        self.noise_seeds = tuple(int(s) for s in noise_seeds)
        self.weights_dir = Path(spec.weights_dir if task == "mass" else spec.weights_dir_material)
        self._positions = tuple(positions) if positions is not None else tuple(spec.positions)
        if REPA_P8 in self._positions and self.variant != "repa":
            raise ValueError("P8 (projector) exists only for the REPA checkpoint")

        vae = AutoencoderKL.from_pretrained(str(spec.vae_dir), torch_dtype=torch.float32)
        self.vae = vae.to(self.device, dtype=torch.float32).eval().requires_grad_(False)
        self.vae_config_scaling_factor = float(self.vae.config.scaling_factor)
        self.scaling_factor = SIT_LATENT_SCALE

        net = build_sit_network(self.variant)
        sd = load_sit_state_dict(self.weights_dir)
        net.load_state_dict(sd, strict=True)
        self.denoiser = net.to(self.device, dtype=torch.float32).eval().requires_grad_(False)
        self.patch_size = int(self.denoiser.patch_size)
        self.pos_embed_shape = tuple(self.denoiser.pos_embed.shape)
        if self.pos_embed_shape[1] != SIT_NATIVE_GRID[0] * SIT_NATIVE_GRID[1]:
            raise RuntimeError(f"unexpected pos_embed shape {self.pos_embed_shape}")
        self._pos_by_grid: dict[tuple[int, int], torch.nn.Parameter] = {SIT_NATIVE_GRID: self.denoiser.pos_embed}
        self._grids_used: set[tuple[int, int]] = set()
        self.num_parameters = int(sum(p.numel() for p in self.denoiser.parameters()))
        self.num_parameters_no_projector = int(sum(
            p.numel() for n, p in self.denoiser.named_parameters() if not n.startswith("projectors.")))

        self._captured: dict[str, torch.Tensor] = {}
        self._hooks: list = []
        for pos in self._positions:
            attr, idx = sit_position_target(pos)
            module = getattr(self.denoiser, attr)[idx]
            self._hooks.append(module.register_forward_hook(self._make_hook(pos)))
        self._noise_cache: dict[tuple[int, int, int], torch.Tensor] = {}

    def _make_hook(self, name: str):
        def hook(_module, _inputs, output):
            self._captured[name] = output
        return hook

    def _set_grid(self, gh: int, gw: int) -> None:
        """Install the pos_embed for a ``gh x gw`` token grid (native buffer or bicubic resample, cached)."""
        key = (int(gh), int(gw))
        if key not in self._pos_by_grid:
            native = self._pos_by_grid[SIT_NATIVE_GRID].detach()
            self._pos_by_grid[key] = torch.nn.Parameter(pos_embed_for_grid(native, key), requires_grad=False)
        self.denoiser.pos_embed = self._pos_by_grid[key]
        self.denoiser.x_embedder.strict_img_size = key == SIT_NATIVE_GRID
        self._grids_used.add(key)

    def pos_embed_mode(self) -> str:
        nonnative = sorted(g for g in self._grids_used if g != SIT_NATIVE_GRID)
        if not nonnative:
            return POS_EMBED_NATIVE
        return ";".join(POS_EMBED_INTERP.format(h=g[0]) if g[0] == g[1] else f"sincos16_interp_bicubic_{g[0]}x{g[1]}"
                        for g in nonnative)

    @property
    def positions(self) -> tuple[str, ...]:
        return self._positions

    def describe(self) -> dict[str, object]:
        return {
            "name": self.spec.name,
            "arch": self.spec.arch,
            "variant": self.variant,
            "repo_id": self.spec.repo_id,
            "weights_dir": str(self.weights_dir),
            "denoiser_class": f"{type(self.denoiser).__module__}.{type(self.denoiser).__name__}",
            "num_parameters": self.num_parameters,
            "num_parameters_without_projector": self.num_parameters_no_projector,
            "vae_dir": str(self.spec.vae_dir),
            "vae_scaling_factor": self.scaling_factor,
            "vae_config_scaling_factor": self.vae_config_scaling_factor,
            "forward_process": FORWARD_PROCESS,
            "timestep_input": ("t_model = 1 - sigma (SiT ICPlan: t=1 clean), raw [0,1] into t_embedder"
                               if self.variant == "sit" else
                               "t_model = sigma (REPA SILoss linear: t=0 clean), raw [0,1] into t_embedder"),
            "noise_seeds": list(self.noise_seeds),
            "conditioning": f"null class label {SIT_NULL_CLASS} (y_embedder CFG slot), no CFG",
            "latent": "SD-VAE posterior mean * 0.18215 (fp32 encode)",
            "pos_embed_shape": list(self.pos_embed_shape),
            "pos_embed": self.pos_embed_mode(),
            "token_grids_used": [list(g) for g in sorted(self._grids_used)],
            "hook": "blocks[d-1] output (tokens row-major 16x16); P8 = projectors[0] output reshaped (N,256,768)",
            "autocast_dtype": str(self.autocast_dtype),
            "weight_dtype": "torch.float32",
            "attention": "timm Attention fused (F.scaled_dot_product_attention)",
            "positions": list(self.positions),
            "input_size": SIT_INPUT_SIZE,
            "material_size": int(self.spec.material_size),
        }

    @torch.no_grad()
    def encode(self, images_m11: torch.Tensor) -> torch.Tensor:
        """``[B,3,H,W]`` in ``[-1,1]`` -> latents ``[B,4,H/8,W/8]`` = posterior mean * 0.18215 (fp32)."""
        x = images_m11.to(self.device, dtype=torch.float32)
        return self.vae.encode(x).latent_dist.mean * self.scaling_factor

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Latents -> images in ``[-1, 1]`` (S0 reconstruction check)."""
        return self.vae.decode(latents.to(self.device, torch.float32) / self.scaling_factor).sample.clamp(-1, 1)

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
        """``(1 - sigma) x0 + sigma eps`` with ``sigma = t/1000`` (fp32)."""
        return flow_add_noise_sigma(latents, noise, sigma_from_key_t(t))

    @torch.no_grad()
    def _forward(self, x_in: torch.Tensor, t: int) -> dict[str, torch.Tensor]:
        self._captured.clear()
        n, _, h_lat, w_lat = x_in.shape
        gh, gw = h_lat // self.patch_size, w_lat // self.patch_size
        self._set_grid(gh, gw)
        t_in = torch.full((n,), t_model_from_sigma(self.variant, sigma_from_key_t(t)), device=self.device,
                          dtype=torch.float32)
        y = torch.full((n,), SIT_NULL_CLASS, device=self.device, dtype=torch.long)
        ctx = (torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype)
               if self.autocast_dtype is not None else torch.autocast(device_type=self.device.type, enabled=False))
        with ctx:
            self.denoiser(x_in, t_in, y)
        out: dict[str, torch.Tensor] = {}
        for name in self.positions:
            f = self._captured[name].to(torch.float32)
            if name == REPA_P8:
                f = f.reshape(n, gh * gw, f.shape[-1])
            out[name] = tokens_to_map(f, gh, gw)
        self._captured.clear()
        return out

    @torch.no_grad()
    def features_from_latents(self, latents: torch.Tensor, timesteps: Sequence[int]) -> dict[str, torch.Tensor]:
        """``{layer_key(pos, t): [B, C, 16, 16] fp32}`` (K-seed average for t>0)."""
        b = latents.shape[0]
        k = len(self.noise_seeds)
        eps = self.noise(tuple(latents.shape[1:]))
        result: dict[str, torch.Tensor] = {}
        for t in timesteps:
            if int(t) == 0:
                for pos, f in self._forward(latents, 0).items():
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
        return {p: (REPA_Z_DIM if p == REPA_P8 else SIT_HIDDEN) for p in self.positions}

    def close(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


class DitDepthsFeatureExtractor(DiffusionFeatureExtractor):
    """The accepted DiT-XL/2 extractor, hooked on ``spec.depths`` instead of ``DIT_BLOCK_DEPTHS``.

    Everything else (VAE, DDPM forward process, null class, bf16 autocast, K = 4 seeds, token
    reshape) is inherited unchanged from :class:`DiffusionFeatureExtractor`.
    """

    def __init__(self, spec: DitDepthsSpec, task: str = "mass", device: str = "cuda:0",
                 autocast_dtype: torch.dtype | None = torch.bfloat16, noise_seeds: Sequence[int] = NOISE_SEEDS) -> None:
        self._depths = tuple(int(d) for d in spec.depths)
        self.extra_spec = spec
        super().__init__(spec.base_spec, task=task, device=device, autocast_dtype=autocast_dtype,
                         noise_seeds=noise_seeds)

    def _init_dit(self) -> None:
        from diffusers import DiTTransformer2DModel

        dit = DiTTransformer2DModel.from_pretrained(str(self.weights_dir), subfolder="transformer")
        self.denoiser = dit.to(self.device, dtype=torch.float32).eval().requires_grad_(False)
        self.patch_size = int(self.denoiser.config.patch_size)
        self.cond = None
        for depth in self._depths:
            block = self.denoiser.transformer_blocks[depth - 1]
            self._hooks.append(block.register_forward_hook(self._make_hook(f"L{depth}", tokens=True)))

    @property
    def positions(self) -> tuple[str, ...]:
        return tuple(f"L{d}" for d in self._depths)

    def describe(self) -> dict[str, object]:
        d = super().describe()
        d["name"] = self.extra_spec.name
        d["arch"] = self.extra_spec.arch
        d["hooked_depths"] = list(self._depths)
        d["extractor"] = "DitDepthsFeatureExtractor (DiffusionFeatureExtractor with extra hook depths)"
        return d


def image_m11_from_rgb01(rgb01: np.ndarray) -> torch.Tensor:
    """Alias of :func:`diffusion_backbone.to_m11`."""
    return to_m11(rgb01)
