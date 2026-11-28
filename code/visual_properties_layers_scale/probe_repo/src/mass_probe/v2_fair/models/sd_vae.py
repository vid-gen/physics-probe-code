"""SD-family VAE latent baselines (protocol v2_fair; supplementary run 2026-10).

Rows (configuration identifiers, shared by all experiments):
* ``sdvae_latent``   -- the SD1.5 VAE (AutoencoderKL, 4 channels, f8). Same weight snapshot and same loading as the sd15_unet row
  (``variant="fp16"`` weight files -> fp32, = v1 ``diffusion_backbone.DiffusionFeatureExtractor``).
  The SD2.1-base VAE **encoder + quant_conv (108 tensors) are byte-identical to SD1.5** (only decoder/post_quant_conv differ),
  so the latents are bit-identical and there is no separate sd21vae_latent row.
* ``sd35vae_latent`` -- the SD3.5-Medium VAE (AutoencoderKL, 16 channels, f8), same snapshot as the sd35_medium row, fp32 weights.

Unified VAE latent definition: input RGB normalised to [-1,1]; ``latent = vae.encode(x).latent_dist.mean``
(fp32, not multiplied by scaling_factor, shift_factor not subtracted); no noise, no sigma; no denoising network.
The only "position" is ``latent`` (store key = ``latent``, same naming rule as the noise-free keys of image encoders). Token grid = latent grid
(mass 256 -> 32x32, material 512 -> 64x64, 8 px per cell, finer than the 16 px grid of ViT-L/16).

Material valid: on the 64x64 grid every 16 px cell consists of exactly 4 cells of 8 px; 16 px cell occupancy >=0.5 implies at least one 8 px cell >=0.5,
so no new invalid instances appear outside the frozen global drop set (if any did, the readout removes them by the exclude_from_invalid_union rule and marks "different pair set").
These rows do not take part in building the frozen drop set (exclude_from_invalid_union=True; the drop-set file is unchanged).

``SdVaeCore`` is also reused for per-frame encoding in Genesis / SSv2 and IntPhys: ``encode_m11(x_m11[B,3,H,W]) -> [B,C,H/8,W/8]``.
Each pipeline keeps its own pixel normalisation convention: v2_fair single frame/spins = ``(x01-0.5)/0.5`` (= NoisyLatentExtractor); Genesis/SSv2/IntPhys
= ``x01*2-1`` (= wanvae_latent row).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, Optional

from mass_probe.v2_fair.common import ModelSpec

FAMILY = "sd_vae"
POSITIONS = ("latent",)
_PRECISION = ("VAE encoder fp32 weights + fp32 encode (no autocast); latent = posterior mean, "
              "no scaling_factor / shift_factor, no noise")

ROWS: Dict[str, Dict[str, Any]] = {
    "sdvae_latent": dict(src="sd15", variant="fp16", channels=4, approx_params_m=34.2,
                         repo_id="stable-diffusion-v1-5/stable-diffusion-v1-5 vae/ (same snapshot as sd15_unet)"),
    "sd35vae_latent": dict(src="sd35", variant=None, channels=16, approx_params_m=34.3,
                           repo_id="AI-ModelScope/stable-diffusion-3.5-medium vae/ (same snapshot as sd35_medium)"),
}


def weights_dir(row: str) -> str:
    """Same snapshot directory as the corresponding denoiser row (vae/ subdirectory)."""
    if ROWS[row]["src"] == "sd15":
        from mass_probe.features.diffusion_backbone import DIFFUSION_SPECS

        return DIFFUSION_SPECS["sd15_unet"].weights_dir
    from mass_probe.features.sd3_backbone import SD3_SPECS

    return SD3_SPECS["sd35_medium"].weights_dir


def _spec(row: str) -> ModelSpec:
    r = ROWS[row]
    return ModelSpec(
        name=row, family=FAMILY, input_side=256, positions=POSITIONS, noise_grid=None, precision=_PRECISION,
        weights_dir=weights_dir(row), env="v2f_diffusion", material_side=512, noise_grid_material=None,
        resize="tv_bilinear_aa",
        batch_size=32, batch_size_material=8, model_dtype="float32", autocast_dtype=None,
        extra={
            "validity_position": "latent",
            "exclude_from_invalid_union": True,
            "repo_id": r["repo_id"], "approx_params_m": r["approx_params_m"], "arch": "vae_encoder",
            "latent_channels": r["channels"], "latent_stride_px": 8,
            "latent_definition": "vae.encode((x01-0.5)/0.5).latent_dist.mean, fp32, no scale/shift, no noise",
            "role": "VAE latent baseline (2026-10)",
        },
    )


SPECS: Dict[str, ModelSpec] = {name: _spec(name) for name in ROWS}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


class SdVaeCore:
    """Core with only the VAE encoder path (shared by the per-frame pipelines). ``encode_m11`` takes RGB already normalised to [-1,1]."""

    def __init__(self, row: str, device: str = "cuda:0") -> None:
        import torch
        from diffusers import AutoencoderKL

        if row not in ROWS:
            raise KeyError(f"unknown VAE row {row!r}; known {sorted(ROWS)}")
        self.row = row
        self.device = torch.device(device)
        self.weights_dir = str(weights_dir(row))
        kw: Dict[str, Any] = {"subfolder": "vae"}
        if ROWS[row]["variant"]:
            kw["variant"] = ROWS[row]["variant"]
        else:
            kw["torch_dtype"] = torch.float32
        vae = AutoencoderKL.from_pretrained(self.weights_dir, **kw)
        self.vae = vae.to(self.device, dtype=torch.float32).eval().requires_grad_(False)
        self.channels = int(self.vae.config.latent_channels)
        if self.channels != ROWS[row]["channels"]:
            raise RuntimeError(f"{row}: latent_channels {self.channels} != {ROWS[row]['channels']}")
        self.n_encode_calls = 0

    def encode_m11(self, x_m11):
        """``[B,3,H,W]`` in [-1,1] -> posterior mean ``[B,C,H/8,W/8]`` fp32 (no scaling, no shift, no noise)."""
        import torch

        with torch.no_grad():
            x = x_m11.to(self.device, dtype=torch.float32)
            with torch.autocast(device_type=self.device.type, enabled=False):
                z = self.vae.encode(x).latent_dist.mean
        self.n_encode_calls += 1
        return z.to(torch.float32)

    def encode_frames_m11(self, x_m11, chunk: int = 8):
        """Per-frame (each frame independent) encoding, a fixed chunk of frames per batch; on OOM the chunk is halved and retried (per-frame results depend on batch composition only through the cuDNN convolution algorithm)."""
        import torch

        while True:
            try:
                outs = [self.encode_m11(x_m11[i:i + chunk]) for i in range(0, x_m11.shape[0], chunk)]
                return torch.cat(outs, 0)
            except torch.cuda.OutOfMemoryError:
                if chunk <= 1:
                    raise
                torch.cuda.empty_cache()
                chunk = max(1, chunk // 2)
                print(f"[sd_vae] OOM -> chunk {chunk}", flush=True)

    def describe(self) -> Dict[str, Any]:
        import torch

        vdir = Path(self.weights_dir) / "vae"
        files = {p.name: _sha256(p) for p in sorted(vdir.glob("*.safetensors"))}
        cfg = dict(self.vae.config)
        return {
            "row": self.row, "weights_dir": self.weights_dir, "vae_files_sha256": files,
            "vae_class": type(self.vae).__name__, "latent_channels": self.channels,
            "config_scaling_factor_not_applied": cfg.get("scaling_factor"),
            "config_shift_factor_not_applied": cfg.get("shift_factor"),
            "precision": _PRECISION, "load": ROWS[self.row].get("variant") or "fp32 weights",
            "tf32": {"matmul": bool(torch.backends.cuda.matmul.allow_tf32), "cudnn": bool(torch.backends.cudnn.allow_tf32)},
            "num_parameters_encoder": int(sum(p.numel() for n, p in self.vae.named_parameters()
                                              if n.startswith(("encoder.", "quant_conv.")))),
        }


class SdVaeExtractor:
    """common.Extractor protocol: ``extract(x01, sigma=None, seed=None) -> {"latent": [B, h, w, C] fp32}``."""

    internal_k_average = False

    def __init__(self, spec: ModelSpec, device: str = "cuda:0") -> None:
        self.spec = spec
        self.positions = tuple(spec.positions)
        self.core = SdVaeCore(spec.name, device)
        self.device = self.core.device
        self.last_globals: Dict[str, Any] = {}

    def extract(self, x, sigma: Optional[float] = None, seed: Optional[int] = None):
        if sigma not in (None, 0, 0.0):
            raise ValueError(f"{self.spec.name}: VAE latent baseline has no sigma (got {sigma})")
        x_m11 = (x.to(self.device, dtype=__import__("torch").float32) - 0.5) / 0.5
        z = self.core.encode_m11(x_m11)
        return {"latent": z.permute(0, 2, 3, 1).contiguous()}

    def describe(self) -> Dict[str, Any]:
        d = self.core.describe()
        d["input_normalisation"] = "(x01 - 0.5) / 0.5 -> [-1, 1] (= v2_fair NoisyLatentExtractor)"
        d["positions"] = list(self.positions)
        return d


def build(spec: ModelSpec, device: str = "cuda:0") -> SdVaeExtractor:
    return SdVaeExtractor(spec, device)
