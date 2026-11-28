"""Frozen Wan2.1-T2V-1.3B (video DiT) single-frame feature adapter for the mass / material probes.

Plan: ``$ROOT/diffusion_encoder/plans/video_plan_v1.0.txt`` section 1 (fixed
representation definition).  Public API identical to
:class:`mass_probe.features.diffusion_backbone.DiffusionFeatureExtractor`
(``encode / decode / noise / add_noise / features_from_latents / extract /
feature_dims / positions / describe / close / weights_dir / noise_seeds /
num_parameters``), structure copied from :mod:`mass_probe.features.flux_backbone`.

Model: ``Wan-AI/Wan2.1-T2V-1.3B-Diffusers`` (Apache-2.0, not gated; loaded from the
modelscope mirror of the same name, diffusers layout).  ``WanTransformer3DModel``:
30 ``WanTransformerBlock`` (self-attn with 3D RoPE -> cross-attn to umT5 -> FFN),
hidden 1536, patch ``(1, 2, 2)``.  ``AutoencoderKLWan``: causal 3D VAE, 16 latent
channels, /8 spatial, /4 temporal with the first frame compressed alone.

Representation (diffusers 0.40 conventions; file:line evidence in the execution log)
-----------------------------------------------------------------------------------
Single frame, T2V mode (T = 1):
``image in [-1, 1]`` ``[B,3,H,W]`` -> video ``[B,3,1,H,W]`` -> Wan-VAE encoder (fp32)
posterior **mean** (``AutoencoderKLWan._encode``: chunk 0 = ``x[:, :, :1]`` alone,
so 1 frame -> 1 latent frame ``[16, 1, H/8, W/8]``) -> per-channel normalisation
``x0 = (mean - latents_mean) / latents_std`` (as ``pipeline_wan_i2v`` /
``pipeline_wan_video2video`` encode; inverse in ``pipeline_wan`` decode)
-> flow-matching forward ``x_sigma = (1 - sigma) x0 + sigma eps`` (=
``UniPCMultistepScheduler.add_noise`` with ``use_flow_sigmas``), **no** flow_shift
-> **one** transformer forward with ``timestep = 1000 * sigma`` (the pipeline
passes ``scheduler.timesteps = sigmas * num_train_timesteps``; ``WanTransformer3DModel``
feeds it to ``Timesteps`` unscaled) and the empty-prompt umT5 embedding (no CFG,
no default negative prompt) -> block outputs captured by forward hooks.

Store keys keep the shared ``<pos>_t<t>`` scheme with ``sigma = t / 1000``; the
grid (equal-SNR to DiT's linear-beta schedule, same as the flow batch) is
``t in {0, 150, 255, 420, 671}`` (mass) / ``{150, 255, 420}`` (material).  For
``t > 0`` the K = 4 fixed noise draws (seed 1000 + k, CPU generator on the latent
shape ``[16, 1, h, w]``) are averaged; ``t = 0`` is a single noiseless forward.

Empty prompt (= ``WanPipeline._get_t5_prompt_embeds("")``, max_sequence_length 512):
``prompt_clean("")`` -> tokenizer padding ``max_length`` 512 + attention mask ->
``UMT5EncoderModel(ids, mask).last_hidden_state`` -> keep the first
``seq_len = mask.sum()`` rows (1 for "", the ``</s>`` token) and zero-pad to 512 ->
``[1, 512, 4096]``; computed once, text encoder released.

Layer positions (1-based depths): ``L6 / L12 / L18 / L24 / L30`` = output of
``blocks[d - 1]`` (``[B, F*gh*gw, 1536]``, before ``norm_out``).  Token order is
``patch_embedding`` (Conv3d stride (1,2,2)) ``.flatten(2).transpose(1, 2)`` i.e.
frame-major, then row, then column; with ``F = 1`` the tokens are row-major on
``(H/16, W/16)`` and are reshaped back to ``[B, 1536, H/16, W/16]`` float32.

``diffusers`` / ``transformers`` are imported lazily (inside the extractor) so
importing this module works without them (pure helpers are unit-tested).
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
    "WAN_BLOCK_DEPTHS",
    "WAN_MASS_TIMESTEPS",
    "WAN_MATERIAL_TIMESTEPS",
    "WAN_PIXEL_STRIDE",
    "WAN_POSITIONS",
    "WAN_SPECS",
    "WAN_T5_MAX_SEQUENCE_LENGTH",
    "WanFeatureExtractor",
    "WanModelSpec",
    "flow_add_noise",
    "layer_key",
    "normalize_latents",
    "parse_layer_key",
    "psnr",
    "to_m11",
    "wan_sigma",
    "wan_timestep",
    "wan_tokens_to_map",
]

PathLike = str | Path

WAN_BLOCK_DEPTHS: tuple[int, ...] = (6, 12, 18, 24, 30)
WAN_POSITIONS: tuple[str, ...] = tuple(f"L{d}" for d in WAN_BLOCK_DEPTHS)
WAN_MASS_TIMESTEPS: tuple[int, ...] = (0, 150, 255, 420, 671)
WAN_MATERIAL_TIMESTEPS: tuple[int, ...] = (150, 255, 420)
WAN_T5_MAX_SEQUENCE_LENGTH: int = 512
WAN_PIXEL_STRIDE: int = 16
WAN_PATCH_SIZE: tuple[int, int, int] = (1, 2, 2)
FORWARD_PROCESS = "flow_matching sigma=t/1000, x=(1-sigma)x0+sigma*eps, no flow_shift; timestep input = 1000*sigma"

_WAN13 = f"{_MS_DIR}/Wan-AI--Wan2.1-T2V-1.3B-Diffusers/snapshots/master"


@dataclass(frozen=True)
class WanModelSpec:
    """Static description of the Wan encoder (same attributes as ``DiffusionModelSpec``).

    ``mass_image_size``: letterbox side of the ABO mass store (256 main, 512 sensitivity).
    """

    name: str
    display: str
    arch: str
    repo_id: str
    weights_dir: str
    weights_dir_material: str
    approx_params_m: float
    mass_image_size: int = 256
    fp16_variant: bool = False
    hidden_dim: int = 1536

    @property
    def positions(self) -> tuple[str, ...]:
        return WAN_POSITIONS

    @property
    def family(self) -> str:
        return "diffusion"


_REPO = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers (modelscope mirror, same name; Apache-2.0)"
WAN_SPECS: dict[str, WanModelSpec] = {
    "wan21_1p3b": WanModelSpec("wan21_1p3b", "wan21_1p3b", "wan", _REPO, _WAN13, _WAN13, 1418.9, 256),
    "wan21_1p3b_512": WanModelSpec("wan21_1p3b_512", "wan21_1p3b_512", "wan", _REPO, _WAN13, _WAN13, 1418.9, 512),
}


def wan_sigma(t: int) -> float:
    """Flow-matching noise level of the store key ``t``: ``sigma = t / 1000``."""
    return float(int(t)) / 1000.0


def wan_timestep(t: int) -> float:
    """Transformer ``timestep`` input for key ``t``: ``1000 * sigma`` (= ``t``; pipeline convention)."""
    return 1000.0 * wan_sigma(t)


def flow_add_noise(latents: torch.Tensor, noise: torch.Tensor, t: int) -> torch.Tensor:
    """``x_sigma = (1 - sigma) x0 + sigma eps`` (= UniPC ``add_noise`` with ``use_flow_sigmas``)."""
    s = wan_sigma(t)
    return (1.0 - s) * latents + s * noise


def normalize_latents(z: torch.Tensor, mean: Sequence[float], std: Sequence[float]) -> torch.Tensor:
    """Per-channel ``(z - mean) / std`` on ``[B, C, F, h, w]`` (WanPipeline-family convention)."""
    c = z.shape[1]
    m = torch.as_tensor(list(mean), dtype=z.dtype, device=z.device).view(1, c, 1, 1, 1)
    s = torch.as_tensor(list(std), dtype=z.dtype, device=z.device).view(1, c, 1, 1, 1)
    return (z - m) / s


def denormalize_latents(z: torch.Tensor, mean: Sequence[float], std: Sequence[float]) -> torch.Tensor:
    """Inverse of :func:`normalize_latents` (= ``latents / (1/std) + mean`` in ``pipeline_wan``)."""
    c = z.shape[1]
    m = torch.as_tensor(list(mean), dtype=z.dtype, device=z.device).view(1, c, 1, 1, 1)
    s = torch.as_tensor(list(std), dtype=z.dtype, device=z.device).view(1, c, 1, 1, 1)
    return z * s + m


def wan_tokens_to_map(tokens: torch.Tensor, gf: int, gh: int, gw: int, frame: int = 0) -> torch.Tensor:
    """Frame-major, row-major tokens ``[B, gf*gh*gw, C]`` -> map ``[B, C, gh, gw]`` of latent frame ``frame``.

    Order = ``Conv3d(...)(x).flatten(2).transpose(1, 2)`` on ``[B, C, gf, gh, gw]``.
    """
    b, n, c = tokens.shape
    if n != gf * gh * gw:
        raise ValueError(f"token count {n} != grid {gf}x{gh}x{gw}")
    return tokens.reshape(b, gf, gh, gw, c)[:, frame].permute(0, 3, 1, 2).contiguous()


def wan_position_target(position: str) -> int:
    """``"L6"`` -> ``5`` (index into ``WanTransformer3DModel.blocks``)."""
    if position not in WAN_POSITIONS:
        raise ValueError(f"unknown Wan position {position!r}")
    return int(position[1:]) - 1


class WanFeatureExtractor:
    """Single frame -> Wan-VAE -> flow noise to ``sigma = t/1000`` -> one Wan DiT forward -> hooked block outputs.

    Args:
        spec: ``WAN_SPECS[...]``.
        task: ``"mass"`` or ``"material"`` (same weights; recorded only).
        device: torch device string.
        autocast_dtype: transformer autocast dtype (plan: bf16; weights loaded in bf16).
        noise_seeds: the K fixed seeds (plan: 1000..1003).
        text_dtype: umT5 dtype for the one-off empty-prompt encode (bf16 = official Wan T5 release).
    """

    def __init__(
        self,
        spec: WanModelSpec,
        task: str = "mass",
        device: str = "cuda:0",
        autocast_dtype: torch.dtype | None = torch.bfloat16,
        noise_seeds: Sequence[int] = NOISE_SEEDS,
        text_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        from diffusers import AutoencoderKLWan, WanTransformer3DModel

        if task not in ("mass", "material"):
            raise ValueError(f"task must be 'mass' or 'material', got {task!r}")
        if spec.arch != "wan":
            raise ValueError(f"WanFeatureExtractor needs arch 'wan', got {spec.arch!r}")
        self.spec = spec
        self.task = task
        self.device = torch.device(device)
        self.autocast_dtype = autocast_dtype
        self.noise_seeds = tuple(int(s) for s in noise_seeds)
        self.weights_dir = Path(spec.weights_dir if task == "mass" else spec.weights_dir_material)
        self.text_dtype = text_dtype
        self.weight_dtype = torch.bfloat16

        vae = AutoencoderKLWan.from_pretrained(str(self.weights_dir), subfolder="vae", torch_dtype=torch.float32)
        self.vae = vae.to(self.device, dtype=torch.float32).eval().requires_grad_(False)
        self.latents_mean = [float(v) for v in self.vae.config.latents_mean]
        self.latents_std = [float(v) for v in self.vae.config.latents_std]
        self.latent_channels = int(self.vae.config.z_dim)

        sched_path = self.weights_dir / "scheduler" / "scheduler_config.json"
        import json

        sched_cfg = json.loads(sched_path.read_text()) if sched_path.is_file() else {}
        self.scheduler_info = {k: sched_cfg.get(k) for k in ("_class_name", "flow_shift", "use_flow_sigmas",
                                                             "prediction_type", "num_train_timesteps")}

        self._encode_empty_prompt()

        tr = WanTransformer3DModel.from_pretrained(str(self.weights_dir), subfolder="transformer",
                                                   torch_dtype=self.weight_dtype)
        self.denoiser = tr.to(self.device).eval().requires_grad_(False)
        cfg = self.denoiser.config
        self.hidden_dim = int(cfg.num_attention_heads * cfg.attention_head_dim)
        if tuple(cfg.patch_size) != WAN_PATCH_SIZE:
            raise ValueError(f"unexpected patch size {cfg.patch_size}")

        self._captured: dict[str, torch.Tensor] = {}
        self._hooks: list = []
        for pos in WAN_POSITIONS:
            block = self.denoiser.blocks[wan_position_target(pos)]
            self._hooks.append(block.register_forward_hook(self._make_hook(pos)))
        self.num_parameters = int(sum(p.numel() for p in self.denoiser.parameters()))
        self._noise_cache: dict[tuple[int, ...], torch.Tensor] = {}

    def _encode_empty_prompt(self) -> None:
        from diffusers.pipelines.wan.pipeline_wan import prompt_clean
        from transformers import AutoTokenizer, UMT5EncoderModel

        wd = str(self.weights_dir)
        tok = AutoTokenizer.from_pretrained(wd, subfolder="tokenizer")
        te = UMT5EncoderModel.from_pretrained(wd, subfolder="text_encoder", torch_dtype=self.text_dtype)
        te = te.to(self.device).eval()
        L = WAN_T5_MAX_SEQUENCE_LENGTH
        enc = tok([prompt_clean(EMPTY_PROMPT)], padding="max_length", max_length=L, truncation=True,
                  add_special_tokens=True, return_attention_mask=True, return_tensors="pt")
        ids, mask = enc.input_ids, enc.attention_mask
        seq_len = int(mask.gt(0).sum(dim=1)[0])
        with torch.no_grad():
            h = te(ids.to(self.device), mask.to(self.device)).last_hidden_state.to(self.text_dtype)
        cond = torch.zeros(1, L, h.shape[-1], dtype=self.text_dtype, device=self.device)
        cond[0, :seq_len] = h[0, :seq_len]
        self.cond_seq = cond.to(self.weight_dtype)
        self.prompt_seq_len = seq_len
        self.prompt_input_ids_head = ids[0, :4].tolist()
        self.text_encoder_class = type(te).__name__
        del te, h
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _make_hook(self, name: str):
        def hook(_module, _inputs, output):
            self._captured[name] = output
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
            "hidden_dim": self.hidden_dim,
            "patch_size": list(cfg.patch_size),
            "weight_dtype": str(self.weight_dtype),
            "vae_latents_mean": self.latents_mean,
            "vae_latents_std": self.latents_std,
            "latent_channels": self.latent_channels,
            "scheduler_config": self.scheduler_info,
            "forward_process": FORWARD_PROCESS,
            "timestep_input": "1000*sigma passed as `timestep` (pipeline passes scheduler.timesteps in [0,1000]; no internal x1000)",
            "noise_seeds": list(self.noise_seeds),
            "conditioning": (f"empty prompt '': umT5 last_hidden_state with attention mask, first seq_len={self.prompt_seq_len} "
                             f"rows kept, zero-padded to max_sequence_length={WAN_T5_MAX_SEQUENCE_LENGTH} "
                             "(= WanPipeline._get_t5_prompt_embeds); no CFG, no negative prompt"),
            "text_encoder_dtype": str(self.text_dtype),
            "prompt_input_ids_head": self.prompt_input_ids_head,
            "frames": "single frame T=1 -> 1 latent frame (causal Wan-VAE, first frame encoded alone)",
            "latent": "(Wan-VAE posterior mean - latents_mean) / latents_std per channel (fp32 encode)",
            "tokens": "patch (1,2,2) -> (H/16, W/16) row-major (flatten(2).transpose(1,2), frame-major)",
            "hook": "blocks[d-1] output (before norm_out)",
            "autocast_dtype": str(self.autocast_dtype),
            "positions": list(self.positions),
            "pixel_stride": WAN_PIXEL_STRIDE,
        }

    @torch.no_grad()
    def encode_video(self, video_m11: torch.Tensor) -> torch.Tensor:
        """``[B,3,F,H,W]`` in ``[-1,1]`` -> normalised latents ``[B,16,1+(F-1)//4,H/8,W/8]`` (fp32)."""
        x = video_m11.to(self.device, dtype=torch.float32)
        post = self.vae.encode(x).latent_dist
        return normalize_latents(post.mean, self.latents_mean, self.latents_std)

    @torch.no_grad()
    def encode(self, images_m11: torch.Tensor) -> torch.Tensor:
        """``[B,3,H,W]`` in ``[-1,1]`` -> single-frame latents ``[B,16,1,H/8,W/8]`` (fp32, normalised)."""
        return self.encode_video(images_m11[:, :, None])

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Normalised latents ``[B,16,F,h,w]`` -> frame 0 image ``[B,3,H,W]`` in ``[-1, 1]`` (S0 check)."""
        z = denormalize_latents(latents.to(self.device, torch.float32), self.latents_mean, self.latents_std)
        return self.vae.decode(z).sample.clamp(-1, 1)[:, :, 0]

    def noise(self, latent_shape: tuple[int, ...]) -> torch.Tensor:
        """``[K, *latent_shape]`` fixed noise (CPU generator, seed 1000+k), cached per shape."""
        key = tuple(int(v) for v in latent_shape)
        if key not in self._noise_cache:
            draws = []
            for seed in self.noise_seeds:
                g = torch.Generator(device="cpu").manual_seed(int(seed))
                draws.append(torch.randn((1,) + key, generator=g, dtype=torch.float32))
            self._noise_cache[key] = torch.cat(draws, 0).to(self.device)
        return self._noise_cache[key]

    def add_noise(self, latents: torch.Tensor, noise: torch.Tensor, t: int) -> torch.Tensor:
        """Flow matching ``(1 - sigma) x0 + sigma eps`` with ``sigma = t/1000`` (fp32)."""
        return flow_add_noise(latents, noise, t)

    @torch.no_grad()
    def forward_tokens(self, x_in: torch.Tensor, t: int) -> dict[str, torch.Tensor]:
        """One transformer forward on ``[n,16,F,h,w]``; returns the raw hooked tokens ``{pos: [n, N, 1536]}``."""
        self._captured.clear()
        n = x_in.shape[0]
        timestep = torch.full((n,), wan_timestep(t), device=self.device, dtype=torch.float32)
        ctx = (torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype)
               if self.autocast_dtype is not None else torch.autocast(device_type=self.device.type, enabled=False))
        with ctx:
            self.denoiser(
                hidden_states=x_in.to(self.device, self.weight_dtype),
                timestep=timestep,
                encoder_hidden_states=self.cond_seq.expand(n, -1, -1),
                return_dict=False,
            )
        out = {name: self._captured[name] for name in self.positions}
        self._captured.clear()
        return out

    @torch.no_grad()
    def _forward(self, x_in: torch.Tensor, t: int) -> dict[str, torch.Tensor]:
        _, _, f, h_lat, w_lat = x_in.shape
        if h_lat % 2 or w_lat % 2:
            raise ValueError(f"latent {h_lat}x{w_lat} not divisible by 2 (Wan patch (1,2,2))")
        gh, gw = h_lat // 2, w_lat // 2
        toks = self.forward_tokens(x_in, t)
        return {name: wan_tokens_to_map(v.to(torch.float32), f, gh, gw, frame=0) for name, v in toks.items()}

    @torch.no_grad()
    def features_from_latents(self, latents: torch.Tensor, timesteps: Sequence[int]) -> dict[str, torch.Tensor]:
        """``{layer_key(pos, t): [B, 1536, h/2, w/2] fp32}`` (K-seed average for t>0); latents ``[B,16,1,h,w]``."""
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
        """Channel dim per position (all = transformer inner dim 1536)."""
        return {p: self.hidden_dim for p in self.positions}

    def close(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


def image_m11_from_rgb01(rgb01: np.ndarray) -> torch.Tensor:
    """Alias of :func:`diffusion_backbone.to_m11` (``[H,W,3]`` in [0,1] -> ``[1,3,H,W]`` in [-1,1])."""
    return to_m11(rgb01)


WAN_VAE_TEMPORAL_STRIDE: int = 4
WAN_CLIP_FRAMES: int = 17


def wan_latent_num_frames(num_frames: int) -> int:
    """Number of latent frames for a ``num_frames``-frame clip (``1 + (T - 1) // 4``; requires ``T = 1 + 4k``)."""
    t = int(num_frames)
    if t < 1 or (t - 1) % WAN_VAE_TEMPORAL_STRIDE:
        raise ValueError(f"Wan-VAE clip length must be 1 + 4k, got {t}")
    return 1 + (t - 1) // WAN_VAE_TEMPORAL_STRIDE


def wan_latent_frame_groups(num_frames: int) -> list[list[int]]:
    """Clip-frame indices that each latent frame encodes: ``[[0], [1..4], [5..8], ...]`` (causal VAE chunks)."""
    n_lat = wan_latent_num_frames(num_frames)
    groups = [[0]]
    for k in range(1, n_lat):
        groups.append(list(range(1 + WAN_VAE_TEMPORAL_STRIDE * (k - 1), 1 + WAN_VAE_TEMPORAL_STRIDE * k)))
    return groups


def wan_tokens_to_video_map(tokens: torch.Tensor, gf: int, gh: int, gw: int) -> torch.Tensor:
    """Frame-major, row-major tokens ``[B, gf*gh*gw, C]`` -> ``[B, C, gf, gh, gw]`` (all latent frames).

    Inverse of ``patch_embedding(x).flatten(2).transpose(1, 2)`` on ``[B, C, gf, gh, gw]``
    (``transformer_wan.py`` forward); ``[:, :, f]`` equals ``wan_tokens_to_map(..., frame=f)``.
    """
    b, n, c = tokens.shape
    if n != gf * gh * gw:
        raise ValueError(f"token count {n} != grid {gf}x{gh}x{gw}")
    return tokens.reshape(b, gf, gh, gw, c).permute(0, 4, 1, 2, 3).contiguous()


def frame_sequential_noise(seeds: Sequence[int], channels: int, num_latent_frames: int, h: int, w: int) -> torch.Tensor:
    """``[K, C, F, h, w]`` fixed noise, drawn **frame by frame** from one CPU generator per seed.

    For seed ``s``: ``g = Generator().manual_seed(s)``; latent frame ``f`` is
    ``randn((1, C, 1, h, w), generator=g)`` drawn in order ``f = 0, 1, ...`` and
    concatenated on the frame axis.  Hence latent frame 0 is bit-identical to the
    single-frame draw ``randn((1, C, 1, h, w))`` of :meth:`WanFeatureExtractor.noise`
    for every clip length (T = 1 and T = 17 share frame-0 noise).
    """
    out = []
    for seed in seeds:
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        frames = [torch.randn((1, int(channels), 1, int(h), int(w)), generator=g, dtype=torch.float32)
                  for _ in range(int(num_latent_frames))]
        out.append(torch.cat(frames, dim=2))
    return torch.cat(out, 0)


def latent_frame_coverage(frame_cov: torch.Tensor) -> torch.Tensor:
    """Per-clip-frame token coverage ``[B, T, gh, gw]`` -> per-latent-frame coverage ``[B, F, gh, gw]``.

    Latent frame 0 = clip frame 0; latent frame ``k >= 1`` = mean of the 4 clip
    frames ``1+4(k-1) .. 4k`` it encodes (plan section 3).
    """
    if frame_cov.dim() != 4:
        raise ValueError(f"frame_cov must be [B, T, gh, gw], got {tuple(frame_cov.shape)}")
    groups = wan_latent_frame_groups(frame_cov.shape[1])
    return torch.stack([frame_cov[:, g].mean(1) for g in groups], dim=1)


def coverage_weighted_pool(
    maps: torch.Tensor, cov: torch.Tensor, min_tokens: float = 1.0, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    """Coverage-weighted mean over all valid latent frames.

    Args:
        maps: ``[B, C, F, gh, gw]`` token maps.
        cov: ``[B, F, gh, gw]`` coverage weights in ``[0, 1]``.
        min_tokens: a latent frame whose total coverage ``sum_p cov`` is below this
            (i.e. covers < 1 token) is dropped (weight 0).

    Returns:
        ``(pooled [B, C] fp32, frame_valid [B, F] bool)``.  If no frame is valid the
        pooled vector is 0 (denominator floored at ``eps``), as in ``pooled_from_patch_weights``.
    """
    if maps.dim() != 5 or cov.dim() != 4 or maps.shape[0] != cov.shape[0] or tuple(maps.shape[2:]) != tuple(cov.shape[1:]):
        raise ValueError(f"shape mismatch maps {tuple(maps.shape)} vs cov {tuple(cov.shape)}")
    cov = cov.to(torch.float32)
    frame_valid = cov.sum(dim=(-2, -1)) >= float(min_tokens)
    w = cov * frame_valid[:, :, None, None].to(cov.dtype)
    num = torch.einsum("bfhw,bcfhw->bc", w, maps.to(torch.float32))
    den = w.sum(dim=(1, 2, 3)).clamp_min(eps)
    return num / den[:, None], frame_valid


class WanVideoFeatureExtractor(WanFeatureExtractor):
    """Multi-frame (``T = 1 + 4k``, e.g. 17) variant: one DiT forward over the whole clip.

    ``[B,3,T,H,W]`` -> causal Wan-VAE ``[B,16,F,h,w]`` (``F = 1 + (T-1)//4``) -> flow noise
    (K = 4 seeds, frame-sequential draws so that latent frame 0 shares the single-frame
    noise) -> **one** transformer forward over all ``F*h/2*w/2`` tokens (3D RoPE, full
    3D self-attention) at ``timestep = 1000 sigma`` -> hooked block outputs reshaped
    frame-major to ``[B, 1536, F, h/2, w/2]``.  Single-frame methods are inherited
    unchanged (``extract`` / ``features_from_latents`` = T = 1 protocol).
    """

    def noise_video(self, latent_shape: tuple[int, ...]) -> torch.Tensor:
        """``[K, 16, F, h, w]`` frame-sequential fixed noise (see :func:`frame_sequential_noise`), cached."""
        c, f, h, w = (int(v) for v in latent_shape)
        key = ("video", c, f, h, w)
        if key not in self._noise_cache:
            self._noise_cache[key] = frame_sequential_noise(self.noise_seeds, c, f, h, w).to(self.device)
        return self._noise_cache[key]

    @torch.no_grad()
    def _forward_video(self, x_in: torch.Tensor, t: int) -> dict[str, torch.Tensor]:
        _, _, f, h_lat, w_lat = x_in.shape
        if h_lat % 2 or w_lat % 2:
            raise ValueError(f"latent {h_lat}x{w_lat} not divisible by 2 (Wan patch (1,2,2))")
        gh, gw = h_lat // 2, w_lat // 2
        toks = self.forward_tokens(x_in, t)
        return {name: wan_tokens_to_video_map(v.to(torch.float32), f, gh, gw) for name, v in toks.items()}

    @torch.no_grad()
    def features_from_video_latents(self, latents: torch.Tensor, timesteps: Sequence[int]) -> dict[str, torch.Tensor]:
        """``{layer_key(pos, t): [B, 1536, F, h/2, w/2] fp32}`` (K-seed average for t > 0); latents ``[B,16,F,h,w]``."""
        b = latents.shape[0]
        k = len(self.noise_seeds)
        eps = self.noise_video(tuple(latents.shape[1:]))
        result: dict[str, torch.Tensor] = {}
        for t in timesteps:
            if int(t) == 0:
                for pos, f in self._forward_video(latents, 0).items():
                    result[layer_key(pos, 0)] = f
                continue
            x0 = latents[:, None].expand(b, k, *latents.shape[1:])
            x_t = self.add_noise(x0, eps[None].expand(b, k, *eps.shape[1:]), int(t))
            feats = self._forward_video(x_t.reshape(b * k, *latents.shape[1:]).contiguous(), int(t))
            for pos, f in feats.items():
                result[layer_key(pos, int(t))] = f.reshape(b, k, *f.shape[1:]).mean(1)
        return result

    @torch.no_grad()
    def extract_video(self, video_m11: torch.Tensor, timesteps: Sequence[int]) -> dict[str, torch.Tensor]:
        """``[B,3,T,H,W]`` in ``[-1,1]`` (``T = 1 + 4k``) -> ``{key: [B, 1536, F, H/16, W/16]}``."""
        wan_latent_num_frames(video_m11.shape[2])
        return self.features_from_video_latents(self.encode_video(video_m11), timesteps)

    def describe(self) -> dict[str, object]:
        d = super().describe()
        d.update({
            "frames": ("clip of T = 1 + 4k frames -> causal Wan-VAE latent [16, 1+(T-1)//4, H/8, W/8] "
                       "(frame 0 alone, then blocks of 4); one DiT forward over all latent frames"),
            "tokens": "patch (1,2,2) -> (F, H/16, W/16) frame-major then row-major -> map [B, 1536, F, H/16, W/16]",
            "video_noise": ("frame-sequential: per seed one CPU generator, latent frames drawn in order as "
                            "randn((1,16,1,h,w)); frame 0 == single-frame noise"),
        })
        return d
