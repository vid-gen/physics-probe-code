"""Noise protocol for the diffusion / flow / video model families (protocol v2_fair).

This file is not a model module (``SPECS`` is empty, the registry registers no models); it only provides:

1. the unified equal-SNR sigma grids (mass / material) and seeds;
2. for DDPM models (sd15/sd21 = scaled_linear, dit = linear), the mapping of sigma to the equal-SNR integer t under
   **each model's own schedule**;
3. noising formulas (flow matching ``x_σ = (1-σ)x0 + σε``; DDPM ``x_t = √ᾱ_t x0 + √(1-ᾱ_t) ε``) and fixed noise
   (bit-identical to v1);
4. :class:`NoisyLatentExtractor`: wraps the v1 feature extractors (imported and reused, v1 files unchanged) and
   implements ``extract(x01, sigma=None, seed=None) -> {position: [B, gh, gw, C]}`` (the common.Extractor protocol).

Definition of equal SNR (same as the v1 flow batch ``results/flow_probe/summary/snr_conversion_meta.json``)::

    flow matching SNR(σ) = ((1-σ)/σ)^2   DDPM SNR(t) = ᾱ_t / (1-ᾱ_t)
    σ_eq(t) = 1 / (1 + √SNR(t))          (the "equivalent flow σ" of DDPM timestep t)

DDPM σ -> t: the **integer** t in {0..999} minimising |σ_eq(t) - σ| (models were only trained on integer t;
ᾱ uses the float32 ``alphas_cumprod`` of the model's own scheduler, bit-identical to v1 noising). Result (see
:func:`equal_snr_table`)::

    σ        0     .150   .255   .420   .671
    DiT t    0      50    100    200    400   (= v1 DiT grid, |Δσ| ≤ 3.3e-4)
    SD  t    0      32     99    261    568   (v1 SD used 0/50/100/200/400, not equal SNR; |Δσ| ≤ 3.4e-4)

Flow-matching models (flux/sit/repa/sd35/wan) use σ directly; the time fed to the network follows each v1
backbone's convention (key integer t=1000σ): FLUX ``timestep=σ`` (x1000 inside diffusers); SD3.5 / Wan
``timestep=1000σ``; SiT ``t=1-σ``; REPA ``t=σ``.

Seeds: for σ>0, K=4, seed = 1000..1003; each seed draws ``randn`` of latent shape ``(1, *latent_shape)`` from an
independent CPU ``torch.Generator().manual_seed(seed)`` (= the k-th sample of v1 ``noise()``, cached per shape ->
all images of the same shape share these 4 noises, as in v1).
For σ=0, a single noiseless forward (K=1).
"""

from __future__ import annotations

import contextlib
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

SPECS: Dict[str, Any] = {}


def build(spec, device: str = "cuda:0"):
    raise RuntimeError("noise.py is not a model module")


SIGMA_GRID_MASS: Tuple[float, ...] = (0.0, 0.150, 0.255, 0.420, 0.671)
SIGMA_GRID_MATERIAL: Tuple[float, ...] = (0.0, 0.150, 0.255, 0.420)
NOISE_SEEDS: Tuple[int, ...] = (1000, 1001, 1002, 1003)
NOISE_K: int = 4
NUM_TRAIN_TIMESTEPS: int = 1000

DDPM_SCHEDULES: Dict[str, Tuple[str, float, float]] = {
    "sd_scaled_linear": ("scaled_linear", 0.00085, 0.012),
    "dit_linear": ("linear", 0.0001, 0.02),
}
MODEL_SCHEDULE: Dict[str, str] = {"sd15_unet": "sd_scaled_linear", "sd21_unet": "sd_scaled_linear", "dit_xl2": "dit_linear"}


def snr_from_sigma(sigma: float) -> float:
    """Flow-matching SNR = ((1-σ)/σ)^2; σ=0 -> inf."""
    s = float(sigma)
    return math.inf if s == 0.0 else ((1.0 - s) / s) ** 2


def sigma_from_snr(snr: float) -> float:
    """σ_eq = 1/(1+√SNR); SNR=inf -> 0."""
    return 0.0 if math.isinf(snr) else 1.0 / (1.0 + math.sqrt(snr))


def ddpm_alphas_cumprod(schedule: str, num_train_timesteps: int = NUM_TRAIN_TIMESTEPS) -> torch.Tensor:
    """float32 ``alphas_cumprod`` ([T]) identical to diffusers ``DDPMScheduler``.

    diffusers 0.40 scheduling_ddpm.py: linear = ``torch.linspace(b0, b1, T, dtype=float32)``;
    scaled_linear = ``torch.linspace(b0**0.5, b1**0.5, T, dtype=float32) ** 2``; ``cumprod(1 - betas)``.
    """
    kind, b0, b1 = DDPM_SCHEDULES[schedule]
    if kind == "linear":
        betas = torch.linspace(b0, b1, num_train_timesteps, dtype=torch.float32)
    elif kind == "scaled_linear":
        betas = torch.linspace(b0**0.5, b1**0.5, num_train_timesteps, dtype=torch.float32) ** 2
    else:
        raise ValueError(kind)
    return torch.cumprod(1.0 - betas, dim=0)


def ddpm_sigma_eq(alphas_cumprod: torch.Tensor) -> np.ndarray:
    """Equivalent flow σ for every t: 1/(1+√(ᾱ/(1-ᾱ))), float64 [T]."""
    ab = alphas_cumprod.to(torch.float64).cpu().numpy()
    return 1.0 / (1.0 + np.sqrt(ab / (1.0 - ab)))


def ddpm_t_for_sigma(sigma: float, alphas_cumprod: torch.Tensor) -> int:
    """σ -> equal-SNR integer t (argmin_t |σ_eq(t) - σ|); σ=0 -> 0 (noiseless, timestep 0, same as v1 t=0)."""
    s = float(sigma)
    if s == 0.0:
        return 0
    seq = ddpm_sigma_eq(alphas_cumprod)
    return int(np.argmin(np.abs(seq - s)))


def ddpm_t_for_sigma_fractional(sigma: float, alphas_cumprod: torch.Tensor) -> float:
    """σ -> continuous t (linear interpolation in log SNR; = *_t_for_sigma of v1 snr_conversion.csv, for reporting only)."""
    s = float(sigma)
    if s == 0.0:
        return 0.0
    ab = alphas_cumprod.to(torch.float64).cpu().numpy()
    log_snr = np.log(ab / (1.0 - ab))
    target = math.log(snr_from_sigma(s))
    t = np.arange(len(ab), dtype=np.float64)
    return float(np.interp(target, log_snr[::-1], t[::-1]))


def equal_snr_table(sigmas: Sequence[float] = SIGMA_GRID_MASS) -> List[Dict[str, Any]]:
    """Equal-SNR mapping table (written to the report and store meta): one row per σ with the integer t and residual for both DDPM schedules."""
    rows = []
    acs = {k: ddpm_alphas_cumprod(k) for k in DDPM_SCHEDULES}
    for s in sigmas:
        row: Dict[str, Any] = {"sigma": float(s), "flow_snr": snr_from_sigma(s), "flow_key_t": int(round(1000 * float(s)))}
        for name, ac in acs.items():
            t = ddpm_t_for_sigma(s, ac)
            ab = float(ac[t])
            sig_eq = 0.0 if t == 0 else float(ddpm_sigma_eq(ac)[t])
            row[f"{name}_t"] = t
            row[f"{name}_t_frac"] = ddpm_t_for_sigma_fractional(s, ac)
            row[f"{name}_abar"] = ab
            row[f"{name}_snr"] = math.inf if t == 0 else ab / (1.0 - ab)
            row[f"{name}_sigma_eq"] = sig_eq
            row[f"{name}_abs_sigma_gap"] = abs(sig_eq - float(s))
        rows.append(row)
    return rows


def fixed_noise(shape: Sequence[int], seed: int) -> torch.Tensor:
    """``[1, *shape]`` float32 CPU noise: ``randn`` after ``Generator().manual_seed(seed)`` (= a single sample of v1 ``noise()``)."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn((1,) + tuple(int(v) for v in shape), generator=g, dtype=torch.float32)


def flow_noisy(x0: torch.Tensor, eps: torch.Tensor, sigma: float) -> torch.Tensor:
    """Flow matching ``(1-σ)x0 + σε`` (= v1 flow_add_noise, σ = t/1000)."""
    s = float(sigma)
    return (1.0 - s) * x0 + s * eps


def ddpm_noisy(x0: torch.Tensor, eps: torch.Tensor, abar: float) -> torch.Tensor:
    """DDPM ``√ᾱ x0 + √(1-ᾱ) ε`` (= v1 DiffusionFeatureExtractor.add_noise)."""
    a = float(abar)
    return math.sqrt(a) * x0 + math.sqrt(1.0 - a) * eps


def sigma_key_t(sigma: Optional[float]) -> int:
    """σ -> v1-style integer key (1000σ); the σ grid must be an integer multiple of 1e-3."""
    if sigma is None:
        return 0
    t = int(round(1000.0 * float(sigma)))
    if abs(1000.0 * float(sigma) - t) > 1e-6:
        raise ValueError(f"sigma {sigma} is not an integer multiple of 1e-3")
    return t


class NoisyLatentExtractor:
    """Diffusion / flow implementation of the common.Extractor protocol (subclasses only provide the v1 extractor
    and the σ -> network-t mapping).

    Subclasses must set:
        ``self.v1``      the v1 extractor (providing ``encode(x_m11)``, ``_forward(x_in, t)``, ``add_noise(x0, eps, t)``, ``describe()``);
        ``self.kind``    "flow" or "ddpm";
        ``self.positions``  candidate positions (= spec.positions).
    :meth:`_v1_for_side` may be overridden (DiT switches between 256/512 weights by input side).

    ``extract(x01, sigma=None, seed=None)``:
        * x01 ``[B,3,S,S]`` in [0,1] -> ``(x-0.5)/0.5`` in [-1,1] (= v1 build_rgb_transform mean=std=0.5);
        * σ=None or 0: a single noiseless forward (DDPM timestep 0; flow σ=0, same as v1 t=0);
        * σ>0 and seed=int: one noise sample with that seed (00_extract calls K times and averages the pooled results);
        * σ>0 and seed=None: one internal batched forward over K=4 seeds (B*K), then the feature maps are averaged
          (= v1 features_from_latents).
        Returns ``{position: [B, gh, gw, C] float32}``, all positions from the same forward.
    The VAE encoding is cached per input (a batch is encoded only once across different σ/seed).
    """

    kind: str = "flow"
    positions: Tuple[str, ...] = ()
    noise_seeds: Tuple[int, ...] = NOISE_SEEDS
    internal_k_average: bool = True

    def __init__(self) -> None:
        self._lat_src: Optional[torch.Tensor] = None
        self._lat: Optional[torch.Tensor] = None
        self._noise_cache: Dict[Tuple[Tuple[int, ...], int], torch.Tensor] = {}
        self.n_vae_encodes = 0
        self.n_forwards = 0
        self.last_globals: Dict[str, torch.Tensor] = {}

    def _v1_for_side(self, side: int):
        return self.v1

    def t_key(self, sigma: Optional[float]) -> int:
        """σ -> integer t passed to v1 ``_forward`` / ``add_noise`` (flow = 1000σ; DDPM = equal-SNR integer t)."""
        if sigma is None or float(sigma) == 0.0:
            return 0
        if self.kind == "flow":
            return sigma_key_t(sigma)
        return ddpm_t_for_sigma(float(sigma), self._alphas_cumprod())

    def _alphas_cumprod(self) -> torch.Tensor:
        return self.v1.alphas_cumprod

    @property
    def device(self) -> torch.device:
        return self.v1.device

    def _latents(self, x01: torch.Tensor) -> torch.Tensor:
        x01 = x01.to(self.device, torch.float32)
        src = self._lat_src
        if src is not None and src.shape == x01.shape and src.device == x01.device and torch.equal(src, x01):
            return self._lat
        v1 = self._v1_for_side(int(x01.shape[-1]))
        x_m11 = (x01 - 0.5) / 0.5
        if getattr(self, "compute_precision", "bf16_autocast") == "fp32_tf32off":
            lat = torch.cat([v1.encode(x_m11[i : i + 1]) for i in range(x_m11.shape[0])], 0)
        else:
            lat = v1.encode(x_m11)
        self.n_vae_encodes += 1
        self._lat_src, self._lat = x01.clone(), lat
        return lat

    def _noise(self, shape: Tuple[int, ...], seed: int) -> torch.Tensor:
        key = (tuple(int(v) for v in shape), int(seed))
        if key not in self._noise_cache:
            self._noise_cache[key] = fixed_noise(shape, seed).to(self.device)
        return self._noise_cache[key]

    @contextlib.contextmanager
    def _precision_ctx(self):
        """fp32_tf32off: disable matmul/cuDNN TF32 only while this Extractor computes, restoring it afterwards (no process-wide side effects)."""
        if getattr(self, "compute_precision", "bf16_autocast") != "fp32_tf32off":
            yield
            return
        m, c = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            yield
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = m, c

    @torch.no_grad()
    def maps_at_t(self, x01: torch.Tensor, t: int, seed: Optional[int] = None, k_average: bool = True) -> Dict[str, torch.Tensor]:
        """v1 layout ``{pos: [B, C, gh, gw]}`` for a directly given v1 integer t (used for regression checks against the original v1 t grid)."""
        with self._precision_ctx():
            return self._maps_at_t(x01, t, seed)

    def _maps_at_t(self, x01: torch.Tensor, t: int, seed: Optional[int]) -> Dict[str, torch.Tensor]:
        lat = self._latents(x01)
        v1 = self._v1_for_side(int(x01.shape[-1]))
        if int(t) == 0:
            self.n_forwards += 1
            return v1._forward(lat, 0)
        shape = tuple(lat.shape[1:])
        if seed is not None:
            eps = self._noise(shape, seed)
            x_t = v1.add_noise(lat, eps.expand_as(lat), int(t))
            self.n_forwards += 1
            return v1._forward(x_t.contiguous(), int(t))
        b, k = lat.shape[0], len(self.noise_seeds)
        eps = torch.cat([self._noise(shape, s) for s in self.noise_seeds], 0)
        x0 = lat[:, None].expand(b, k, *shape)
        x_t = v1.add_noise(x0, eps[None].expand(b, k, *shape), int(t))
        feats = v1._forward(x_t.reshape(b * k, *shape).contiguous(), int(t))
        self.n_forwards += 1
        return {p: f.reshape(b, k, *f.shape[1:]).mean(1) for p, f in feats.items()}

    @torch.no_grad()
    def maps(self, x01: torch.Tensor, sigma: Optional[float] = None, seed: Optional[int] = None) -> Dict[str, torch.Tensor]:
        """v1 layout ``{pos: [B, C, gh, gw]}`` (σ-grid entry point)."""
        return self.maps_at_t(x01, self.t_key(sigma), seed=seed)

    @torch.no_grad()
    def extract(self, x: torch.Tensor, sigma: Optional[float] = None, seed: Optional[int] = None) -> Dict[str, torch.Tensor]:
        feats = self.maps(x, sigma=sigma, seed=seed)
        return {p: feats[p].permute(0, 2, 3, 1).contiguous().to(torch.float32) for p in self.positions}

    def noise_meta(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "noise_kind": self.kind,
            "noise_seeds": list(self.noise_seeds),
            "noise_draw": "per seed: torch.Generator(cpu).manual_seed(seed); randn((1,*latent_shape)) (= v1, shared across images)",
            "sigma_eq_definition": "flow SNR=((1-s)/s)^2; DDPM SNR=abar/(1-abar); sigma_eq=1/(1+sqrt(SNR))",
        }
        if self.kind == "ddpm":
            ac = self._alphas_cumprod()
            out["sigma_to_t"] = {f"{s:.3f}": ddpm_t_for_sigma(s, ac) for s in SIGMA_GRID_MASS}
            out["sigma_eq_of_t"] = {f"{s:.3f}": (0.0 if s == 0 else float(ddpm_sigma_eq(ac)[ddpm_t_for_sigma(s, ac)]))
                                    for s in SIGMA_GRID_MASS}
            out["forward_process"] = "DDPM x_t = sqrt(abar_t) x0 + sqrt(1-abar_t) eps, integer t = argmin |sigma_eq(t)-sigma|"
        else:
            out["sigma_to_key_t"] = {f"{s:.3f}": sigma_key_t(s) for s in SIGMA_GRID_MASS}
            out["forward_process"] = "flow x_sigma = (1-sigma) x0 + sigma eps"
        return out

    def set_compute_precision(self, mode: str) -> None:
        """``"bf16_autocast"`` (v1 setting) or ``"fp32_tf32off"`` (autocast off; matmul/cuDNN TF32 disabled only while this Extractor computes).

        fp32_tf32off is only meaningful for models with fp32 weights (sd/dit/sit/repa); models with bf16 weights
        (flux/sd35/wan) still compute in bf16 with autocast off.
        """
        import torch as _t

        if mode == "bf16_autocast":
            self.v1.autocast_dtype = _t.bfloat16
        elif mode == "fp32_tf32off":
            self.v1.autocast_dtype = None
        else:
            raise ValueError(f"unknown compute precision {mode!r}")
        self.compute_precision = mode

    def describe(self) -> Dict[str, Any]:
        d = dict(self.v1.describe())
        d["compute_precision"] = getattr(self, "compute_precision", "bf16_autocast")
        if d["compute_precision"] == "fp32_tf32off":
            d["tf32"] = {"matmul": False, "cudnn": False, "scope": "inside extractor calls only"}
        else:
            d["tf32"] = {"matmul": bool(torch.backends.cuda.matmul.allow_tf32), "cudnn": bool(torch.backends.cudnn.allow_tf32)}
        d["vae_encode"] = ("per-image (fp32_tf32off: batch-invariant, avoids cuDNN TF32-off workspace spike at batch 5/6)"
                           if d["compute_precision"] == "fp32_tf32off" else "whole batch (= v1)")
        d.update(self.noise_meta())
        d["v2_wrapper"] = f"{type(self).__module__}.{type(self).__name__} (wraps v1 {type(self.v1).__module__}.{type(self.v1).__name__})"
        d["input_normalisation"] = "(x01 - 0.5) / 0.5 -> [-1, 1] (= v1 build_rgb_transform mean=std=0.5)"
        return d


def common_spec_kwargs() -> Mapping[str, Any]:
    """Common ModelSpec fields of the diffusion / flow / video models (mass 256 / material 512 letterbox, σ grid, K=4, seeds 1000..1003)."""
    return {
        "input_side": 256,
        "material_side": 512,
        "noise_grid": SIGMA_GRID_MASS,
        "noise_grid_material": SIGMA_GRID_MATERIAL,
        "noise_k": NOISE_K,
        "noise_seeds": NOISE_SEEDS,
        "resize": "tv_bilinear_aa",
        "env": "v2f_diffusion",
    }
