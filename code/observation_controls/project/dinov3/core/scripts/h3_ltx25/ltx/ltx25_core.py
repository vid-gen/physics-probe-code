"""LTX-2.5 22B dev transformer -- video-stream feature core (S1-LTX, plan h3_ltx25_plan_v1.0 §3 / §9).

File name is ``ltx25_core.py`` (not ``ltx_core.py`` as in the task card) on purpose: this directory is put on
``sys.path`` by the drivers, and a module called ``ltx_core`` would shadow the official ``ltx_core`` package.

Model path (everything below goes through the official ``ltx_core`` / ``ltx_pipelines`` code at commit
be6d6d0a; nothing of the model is re-implemented):

* transformer: ``LTXVideoOnlyModelConfigurator`` (video stream only, ~26 GB bf16) built by the official
  ``SingleGPUModelBuilder`` from the split-pack dev file ``ltx-2.5-22b-dev-transformer-bf16.safetensors``
  (``LTXV_MODEL_COMFY_RENAMING_MAP``; audio / AV weights are ignored by ``strict=False``; we assert no parameter
  is left on ``meta``).  ``build="av"`` builds the full ``LTXModelConfigurator`` model (smoke comparison only).
* VAE encoder: ``VideoEncoderConfigurator`` + ``VAE_ENCODER_COMFY_KEYS_FILTER`` on ``vae/ltx-2.5-video-vae-bf16``
  (encoder tensors identical to the conv VAE file, S0-LTX), run in **fp32**; its output is the per-channel
  normalised posterior mean ``(mu - mean_of_means) / std_of_means`` (no sampling).
* tokens: ``VideoLatentTools(VideoLatentPatchifier(1), shape, fps).create_initial_state(latent=x_sigma)`` gives the
  official positions (pixel coords, causal fix, time / fps) and the first-latent-frame ``keyframes_mask``;
  ``ltx_pipelines.utils.helpers.modality_from_latent_state(state, context, sigma)`` builds the ``Modality``
  (per-token timesteps = denoise_mask * sigma, model-internal t = 1000 sigma).  ``audio=None`` (official
  ``with_audio=False`` path).
* conditioning: empty prompt "" encoded once by the official ``PromptEncoder`` (Gemma-4-12B + video connector)
  -> ``video_context`` [1, 1024, 4096] bf16 cached in ``empty_prompt_ctx_bf16.pt`` (sha in .json); no CFG.
* noise (= wan rows): x_sigma = (1 - sigma) x0 + sigma eps, sigma grid {0, .150, .255, .420, .671} used directly
  (no shift), K = 4 seeds 1000..1003, eps drawn frame-sequentially from one CPU generator per seed
  (``wan_backbone.frame_sequential_noise``; latent frame 0 == single-frame draw), shared by all clips of a
  shape; sigma = 0 is one noiseless forward; the K token maps are averaged in fp32 before pooling.
* hook: ``transformer_blocks[i]`` forward output ``(video_args, audio_args)`` -> ``video_args.x`` [B, N, 4096]
  (before ``norm_out`` / ``proj_out``), token order (f h w) row-major -> map [B, 4096, F, h, w] fp32.
* precision: bf16 weights, bf16 activations as in the official pipeline (no autocast); VAE fp32; tokens -> fp32.

``tiny=True`` builds a randomly initialised miniature (same classes, fewer layers / smaller dims, same 8x / 32x
VAE strides) for CPU structure tests -- no weight files are touched.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

ROOT = Path(os.environ.get('DATA_ROOT', '.'))
C_DIR = ROOT / "dinov3/core"
if str(C_DIR / "src") not in sys.path:
    sys.path.insert(0, str(C_DIR / "src"))

HERE = Path(__file__).resolve().parent
SNAPSHOT = ROOT / "cache/hf/hub/models--Lightricks--LTX-2.5/snapshots/49b093a39c19169a8a81721dcc541e07e945232f"
TRANSFORMER_PATH = SNAPSHOT / "diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors"
TEXT_ENCODER_PATH = SNAPSHOT / "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"
VAE_PATH = SNAPSHOT / "vae/ltx-2.5-video-vae-bf16.safetensors"
VAE_CONV_PATH = SNAPSHOT / "vae/ltx-2.5-video-vae-conv-bf16.safetensors"
EMPTY_CTX_PATH = HERE / "empty_prompt_ctx_bf16.pt"
TRANSFORMER_BYTES = 42018190584
TRANSFORMER_SHA256 = "792a2bad501ca03262c0bc2ce7a2949e85b142ce18e30894aad5bc849c8e7584"
REPO_ID = "Lightricks/LTX-2.5 @ 49b093a3 (split pack; dev = non-distilled)"
LTX_COMMIT = "be6d6d0a69d11a0a399c462ed92606692e5f8697"

N_BLOCKS = 48
HIDDEN = 4096
LATENT_C = 128
T_STRIDE = 8
S_STRIDE = 32
SIGMA_T = (0, 150, 255, 420, 671)
SIGMA_NAMES = tuple(f"t{t}" for t in SIGMA_T)
NOISE_SEEDS = (1000, 1001, 1002, 1003)
DEFAULT_FPS = 24.0
AUDIO_NOISE_SEED = 2000

TINY = dict(layers=6, heads=2, head_dim=32, audio_heads=2, audio_head_dim=16, ctx_tokens=16)


def latent_num_frames(num_frames: int) -> int:
    t = int(num_frames)
    if t < 1 or (t - 1) % T_STRIDE:
        raise ValueError(f"LTX VAE needs 1 + 8k frames, got {t}")
    return 1 + (t - 1) // T_STRIDE


def latent_frame_groups(num_frames: int) -> List[List[int]]:
    """Clip-frame indices encoded by each latent frame: [[0], [1..8], [9..16], ...] (causal VAE, first frame alone)."""
    n = latent_num_frames(num_frames)
    return [[0]] + [list(range(T_STRIDE * (k - 1) + 1, T_STRIDE * k + 1)) for k in range(1, n)]


def latent_frame_coverage(frame_cov: torch.Tensor) -> torch.Tensor:
    """[B, T, gh, gw] per-clip-frame coverage -> [B, F, gh, gw] (latent frame k = mean of its clip frames)."""
    groups = latent_frame_groups(frame_cov.shape[1])
    return torch.stack([frame_cov[:, g].mean(1) for g in groups], dim=1)


def tokens_to_video_map(tokens: torch.Tensor, f: int, h: int, w: int) -> torch.Tensor:
    """[B, f*h*w, C] (patchifier order (f h w), p=1) -> [B, C, f, h, w]."""
    b, n, c = tokens.shape
    if n != f * h * w:
        raise ValueError(f"token count {n} != grid {f}x{h}x{w}")
    return tokens.reshape(b, f, h, w, c).permute(0, 4, 1, 2, 3).contiguous()


def frame_sequential_noise(seeds: Sequence[int], channels: int, f: int, h: int, w: int) -> torch.Tensor:
    """[K, C, f, h, w] -- the wan rows' function (imported, not re-implemented)."""
    from mass_probe.features.wan_backbone import frame_sequential_noise as _fsn

    return _fsn(seeds, channels, f, h, w)


def default_blocks_for_positions(positions: Sequence[str]) -> List[int]:
    """"L10" -> 9 (output of transformer_blocks[9] = 1-based depth 10)."""
    return [int(p[1:]) - 1 for p in positions]


def file_sha256(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def code_sha() -> Dict[str, str]:
    return {Path(__file__).name: file_sha256(Path(__file__))}


def _assert_materialised(model: torch.nn.Module, what: str) -> None:
    bad = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.is_meta]
    if bad:
        raise RuntimeError(f"{what}: {len(bad)} parameters/buffers still on meta (e.g. {bad[:5]})")


@torch.no_grad()
def compute_empty_prompt_ctx(device: str = "cuda:0", out_path: Path = EMPTY_CTX_PATH) -> Dict[str, object]:
    """Official PromptEncoder (Gemma-4-12B TE + embeddings processor / connectors from the transformer file) on ""."""
    from ltx_pipelines.utils.blocks import PromptEncoder
    from ltx_pipelines.utils.model_paths import ModelPaths

    t0 = time.time()
    dev = torch.device(device)
    paths = ModelPaths.from_split(transformer_path=str(TRANSFORMER_PATH), text_encoder_path=str(TEXT_ENCODER_PATH))
    pe = PromptEncoder(paths, dtype=torch.bfloat16, device=dev)
    out = pe([""])[0]
    v = out.video_encoding.detach().to("cpu", torch.bfloat16).contiguous()
    a = out.audio_encoding.detach().to("cpu", torch.bfloat16).contiguous() if out.audio_encoding is not None else None
    m = out.attention_mask.detach().to("cpu") if out.attention_mask is not None else None
    meta = {
        "prompt": "", "video_context_shape": list(v.shape), "audio_context_shape": list(a.shape) if a is not None else None,
        "attention_mask_shape": list(m.shape) if m is not None else None,
        "attention_mask_sum": float(m.float().sum()) if m is not None else None,
        "dtype": "bfloat16", "text_encoder": str(TEXT_ENCODER_PATH), "transformer_connectors": str(TRANSFORMER_PATH),
        "code": "ltx_pipelines.utils.blocks.PromptEncoder(ModelPaths.from_split(transformer, text_encoder))([''])",
        "ltx_commit": LTX_COMMIT, "seconds": round(time.time() - t0, 1), "created": time.strftime("%F %T"),
        "video_context_finite": bool(torch.isfinite(v.float()).all()),
        "video_context_std": float(v.float().std()), "video_context_mean": float(v.float().mean()),
    }
    out_path = Path(out_path)
    tmp = out_path.with_suffix(".pt.tmp")
    torch.save({"video_context": v, "audio_context": a, "attention_mask": m, "meta": meta}, tmp)
    os.replace(tmp, out_path)
    meta["sha256"] = file_sha256(out_path)
    (out_path.with_suffix(".json")).write_text(json.dumps(meta, indent=1), encoding="utf-8")
    del pe, out
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return meta


def _seeded_init_(model: torch.nn.Module, std: float = 0.02) -> None:
    """Deterministic per-parameter init keyed by parameter NAME, so a video-only and an AV tiny model share the
    same video-stream weights (mirrors the real strict=False loading of one checkpoint into both)."""
    for name, p in model.named_parameters():
        seed = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float32).mul_(std).to(p.dtype))


def build_tiny_transformer(av: bool = False) -> torch.nn.Module:
    from ltx_core.model.transformer.model import LTXModel, LTXModelType
    from ltx_core.model.transformer.rope import LTXRopeType

    t = TINY
    kw = dict(num_attention_heads=t["heads"], attention_head_dim=t["head_dim"], in_channels=LATENT_C,
              out_channels=LATENT_C, num_layers=t["layers"], cross_attention_dim=t["heads"] * t["head_dim"],
              positional_embedding_max_pos=[20, 2048, 2048], timestep_scale_multiplier=1000,
              rope_type=LTXRopeType.SPLIT, double_precision_rope=True, apply_gated_attention=True,
              caption_projection=None, cross_attention_adaln=True, ff_bias=False,
              use_keyframes_abs_pos_embedding=True)
    if av:
        kw.update(audio_num_attention_heads=t["audio_heads"], audio_attention_head_dim=t["audio_head_dim"],
                  audio_in_channels=LATENT_C, audio_out_channels=LATENT_C,
                  audio_cross_attention_dim=t["audio_heads"] * t["audio_head_dim"], audio_ff_bias=False)
        m = LTXModel(model_type=LTXModelType.AudioVideo, **kw)
    else:
        m = LTXModel(model_type=LTXModelType.VideoOnly, **kw)
    _seeded_init_(m)
    return m


def build_tiny_vae() -> torch.nn.Module:
    from ltx_core.model.video_vae import VideoEncoder
    from ltx_core.model.video_vae.enums import LogVarianceType, NormLayerType, PaddingModeType

    blocks = [["res_x", {"num_layers": 1}], ["compress_space_res", {"multiplier": 2}], ["res_x", {"num_layers": 1}],
              ["compress_time_res", {"multiplier": 2}], ["res_x", {"num_layers": 1}],
              ["compress_all_res", {"multiplier": 2}], ["res_x", {"num_layers": 1}],
              ["compress_all_res", {"multiplier": 1}], ["res_x", {"num_layers": 1}]]
    torch.manual_seed(0)
    return VideoEncoder(convolution_dimensions=3, in_channels=3, out_channels=LATENT_C, encoder_blocks=blocks,
                        patch_size=4, norm_layer=NormLayerType.PIXEL_NORM, latent_log_var=LogVarianceType.CONSTANT,
                        encoder_spatial_padding_mode=PaddingModeType.ZEROS)


class LTXVideoCore:
    """Frozen LTX-2.5 video stream: VAE encode + one transformer forward per (sigma, K batch), hooked blocks."""

    def __init__(self, device: str = "cuda:0", blocks: Optional[Sequence[int]] = None, build: str = "video_only",
                 tiny: bool = False, ctx_path: Path = EMPTY_CTX_PATH, vae_path: Path = VAE_PATH,
                 noise_seeds: Sequence[int] = NOISE_SEEDS) -> None:
        from ltx_core.types import SpatioTemporalScaleFactors

        if build not in ("video_only", "av"):
            raise ValueError(build)
        self.device = torch.device(device)
        self.tiny = bool(tiny)
        self.build_mode = build
        self.weight_dtype = torch.bfloat16
        self.noise_seeds = tuple(int(s) for s in noise_seeds)
        self.scale_factors = SpatioTemporalScaleFactors.default()
        if (self.scale_factors.time, self.scale_factors.height, self.scale_factors.width) != (T_STRIDE, S_STRIDE, S_STRIDE):
            raise ValueError(f"unexpected scale factors {self.scale_factors}")
        t0 = time.time()
        if self.tiny:
            self.model = build_tiny_transformer(av=(build == "av")).to(self.device, self.weight_dtype).eval()
            self.vae = build_tiny_vae().to(self.device, torch.float32).eval()
            g = torch.Generator().manual_seed(7)
            d = TINY["heads"] * TINY["head_dim"]
            self.context = (torch.randn((1, TINY["ctx_tokens"], d), generator=g)).to(self.device, self.weight_dtype)
            self.audio_context = torch.randn((1, TINY["ctx_tokens"], TINY["audio_heads"] * TINY["audio_head_dim"]),
                                             generator=g).to(self.device, self.weight_dtype)
            self.ctx_meta = {"tiny": True}
            self.vae_path = None
        else:
            self._build_real(Path(ctx_path), Path(vae_path))
        self.model.requires_grad_(False)
        self.vae.requires_grad_(False)
        self.n_blocks = len(self.model.transformer_blocks)
        self.hidden_dim = int(self.model.inner_dim)
        self.blocks = list(range(self.n_blocks)) if blocks is None else [int(b) for b in blocks]
        if any(b < 0 or b >= self.n_blocks for b in self.blocks):
            raise ValueError(f"blocks {self.blocks} out of range 0..{self.n_blocks - 1}")
        self._captured: Dict[int, torch.Tensor] = {}
        self._hooks = [self.model.transformer_blocks[i].register_forward_hook(self._make_hook(i)) for i in self.blocks]
        self._noise_cache: Dict[tuple, torch.Tensor] = {}
        self.last_velocity: Optional[torch.Tensor] = None
        self.num_parameters = int(sum(p.numel() for p in self.model.parameters()))
        self.load_seconds = round(time.time() - t0, 1)

    def _build_real(self, ctx_path: Path, vae_path: Path) -> None:
        from ltx_core.loader.registry import ModelRegistry
        from ltx_core.loader.single_gpu_model_builder import SingleGPUModelBuilder as Builder
        from ltx_core.model.transformer import (LTXV_MODEL_COMFY_RENAMING_MAP, LTXModelConfigurator,
                                                LTXVideoOnlyModelConfigurator)
        from ltx_core.model.video_vae import VAE_ENCODER_COMFY_KEYS_FILTER, VideoEncoderConfigurator

        if TRANSFORMER_PATH.stat().st_size != TRANSFORMER_BYTES:
            raise RuntimeError(f"{TRANSFORMER_PATH}: size {TRANSFORMER_PATH.stat().st_size} != {TRANSFORMER_BYTES}")
        if not ctx_path.is_file():
            raise FileNotFoundError(f"{ctx_path}: run compute_empty_prompt_ctx first")
        conf = LTXVideoOnlyModelConfigurator if self.build_mode == "video_only" else LTXModelConfigurator
        reg = ModelRegistry(cache_models=False, cache_weights=False)
        self.model = Builder(model_class_configurator=conf, model_path=str(TRANSFORMER_PATH),
                             model_sd_ops=LTXV_MODEL_COMFY_RENAMING_MAP, registry=reg
                             ).build(device=self.device, dtype=self.weight_dtype).eval()
        _assert_materialised(self.model, "transformer")
        if not self.model.supports_keyframes_abs_pos_embedding:
            raise RuntimeError("checkpoint should carry keyframes_abs_pos_embedding (S0-LTX)")
        self.vae = Builder(model_class_configurator=VideoEncoderConfigurator, model_path=str(vae_path),
                           model_sd_ops=VAE_ENCODER_COMFY_KEYS_FILTER, registry=reg
                           ).build(device=self.device, dtype=torch.float32).eval()
        _assert_materialised(self.vae, "vae encoder")
        self.vae_path = vae_path
        ctx = torch.load(ctx_path, map_location="cpu", weights_only=False)
        self.context = ctx["video_context"].to(self.device, self.weight_dtype)
        self.audio_context = (ctx["audio_context"].to(self.device, self.weight_dtype)
                              if ctx.get("audio_context") is not None else None)
        self.ctx_meta = dict(ctx.get("meta", {}))
        self.ctx_meta["file_sha256"] = file_sha256(ctx_path)
        if tuple(self.context.shape) != (1, 1024, HIDDEN):
            raise ValueError(f"empty-prompt context shape {tuple(self.context.shape)} != (1, 1024, {HIDDEN})")

    def _make_hook(self, i: int):
        def hook(_module, _inputs, output):
            self._captured[i] = output[0].x
        return hook

    def close(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    @torch.no_grad()
    def encode_video(self, video_m11: torch.Tensor) -> torch.Tensor:
        """[B, 3, T, H, W] in [-1, 1] (T = 1 + 8k, H, W % 32 == 0) -> normalised posterior mean [B, 128, F, H/32, W/32] fp32."""
        if video_m11.dim() != 5 or video_m11.shape[1] != 3:
            raise ValueError(f"video must be [B,3,T,H,W], got {tuple(video_m11.shape)}")
        latent_num_frames(video_m11.shape[2])
        if video_m11.shape[-1] % S_STRIDE or video_m11.shape[-2] % S_STRIDE:
            raise ValueError(f"H, W must be multiples of 32, got {tuple(video_m11.shape[-2:])}")
        return self.vae(video_m11.to(self.device, torch.float32)).float()

    @torch.no_grad()
    def encode(self, images_m11: torch.Tensor) -> torch.Tensor:
        """[B, 3, H, W] -> [B, 128, 1, H/32, W/32] (single frame T = 1)."""
        return self.encode_video(images_m11[:, :, None])

    def noise_video(self, latent_shape: Sequence[int]) -> torch.Tensor:
        c, f, h, w = (int(v) for v in latent_shape)
        key = ("video", c, f, h, w)
        if key not in self._noise_cache:
            self._noise_cache[key] = frame_sequential_noise(self.noise_seeds, c, f, h, w).to(self.device)
        return self._noise_cache[key]

    @staticmethod
    def add_noise(x0: torch.Tensor, eps: torch.Tensor, sigma: float) -> torch.Tensor:
        s = float(sigma)
        return (1.0 - s) * x0 + s * eps

    def _video_modality(self, x_in: torch.Tensor, sigma: float, fps: float):
        from ltx_core.components.patchifiers import VideoLatentPatchifier
        from ltx_core.tools import VideoLatentTools
        from ltx_core.types import VideoLatentShape
        from ltx_pipelines.utils.helpers import modality_from_latent_state

        n, c, f, h, w = (int(v) for v in x_in.shape)
        tools = VideoLatentTools(VideoLatentPatchifier(patch_size=1), VideoLatentShape(n, c, f, h, w), float(fps),
                                 scale_factors=self.scale_factors)
        state = tools.create_initial_state(self.device, self.weight_dtype,
                                           initial_latent=x_in.to(self.device, self.weight_dtype).contiguous())
        sig = torch.full((n,), float(sigma), device=self.device, dtype=torch.float32)
        ctx = self.context.expand(n, -1, -1).contiguous()
        return modality_from_latent_state(state, ctx, sig), state

    def _audio_noise_modality(self, n: int, video_latent: torch.Tensor, fps: float):
        """Smoke-only: pure-noise audio latent at sigma_audio = 1 (T2AV sampling start), empty-prompt audio context."""
        from ltx_core.components.patchifiers import AudioPatchifier
        from ltx_core.tools import AudioLatentTools
        from ltx_core.types import AudioLatentShape
        from ltx_pipelines.utils.helpers import create_initial_audio_latent, modality_from_latent_state

        if self.audio_context is None:
            raise RuntimeError("no audio context cached")
        a0 = create_initial_audio_latent(video_latent[:1], fps=float(fps), video_scale_factors=self.scale_factors)
        shape = (n,) + tuple(a0.shape[1:])
        g = torch.Generator().manual_seed(AUDIO_NOISE_SEED)
        noise = torch.randn((1,) + tuple(a0.shape[1:]), generator=g).expand(shape).contiguous()
        tools = AudioLatentTools(AudioPatchifier(patch_size=1), AudioLatentShape.from_torch_shape(torch.Size(shape)))
        state = tools.create_initial_state(self.device, self.weight_dtype, initial_latent=noise.to(self.device, self.weight_dtype))
        sig = torch.ones((n,), device=self.device, dtype=torch.float32)
        return modality_from_latent_state(state, self.audio_context.expand(n, -1, -1).contiguous(), sig)

    @torch.no_grad()
    def forward_tokens(self, x_in: torch.Tensor, sigma: float, fps: float = DEFAULT_FPS,
                       audio: Optional[str] = None) -> Dict[int, torch.Tensor]:
        """One transformer forward on x_sigma [n, 128, F, h, w] -> raw hooked tokens {block: [n, F*h*w, D]}.

        ``self.last_velocity`` = model output (velocity, [n, 128, F, h, w] fp32).  ``audio``: None (main path) or
        "noise" (smoke sensitivity check; needs build="av")."""
        n, _c, f, h, w = (int(v) for v in x_in.shape)
        video, _state = self._video_modality(x_in, sigma, fps)
        audio_mod = None
        if audio == "noise":
            if self.build_mode != "av":
                raise RuntimeError("audio='noise' needs build='av'")
            audio_mod = self._audio_noise_modality(n, x_in, fps)
        elif audio is not None:
            raise ValueError(audio)
        self._captured.clear()
        vx, _ax = self.model(video=video, audio=audio_mod, perturbations=None)
        self.last_velocity = tokens_to_video_map(vx.float(), f, h, w)
        out = {i: self._captured.pop(i) for i in self.blocks}
        self._captured.clear()
        return out

    @torch.no_grad()
    def forward_maps(self, x_in: torch.Tensor, sigma: float, fps: float = DEFAULT_FPS,
                     audio: Optional[str] = None) -> Dict[int, torch.Tensor]:
        _n, _c, f, h, w = (int(v) for v in x_in.shape)
        toks = self.forward_tokens(x_in, sigma, fps, audio)
        return {i: tokens_to_video_map(t.float(), f, h, w) for i, t in toks.items()}

    @torch.no_grad()
    def features_from_latents(self, latents: torch.Tensor, sigmas: Sequence[float], fps: float = DEFAULT_FPS,
                              callback: Optional[Callable[[float, Dict[int, torch.Tensor]], None]] = None,
                              block_chunk: Optional[int] = None):
        """latents [B, 128, F, h, w] -> per sigma {block: [B, D, F, h, w] fp32} (K-seed mean for sigma > 0).

        With ``callback`` the maps of one sigma are handed over and dropped (peak memory = one sigma)."""
        b = latents.shape[0]
        k = len(self.noise_seeds)
        shape = tuple(latents.shape[1:])
        out = {} if callback is None else None
        for s in sigmas:
            s = float(s)
            if s == 0.0:
                maps = self.forward_maps(latents, 0.0, fps)
            else:
                eps = self.noise_video(shape)
                x0 = latents[:, None].expand(b, k, *shape)
                x_t = self.add_noise(x0, eps[None].expand(b, k, *shape), s).reshape(b * k, *shape).contiguous()
                toks = self.forward_tokens(x_t, s, fps)
                maps = {}
                for i in list(toks):
                    t = toks.pop(i)
                    f_, h_, w_ = shape[1:]
                    maps[i] = tokens_to_video_map(t.float(), f_, h_, w_).reshape(b, k, -1, f_, h_, w_).mean(1)
                    del t
            if callback is None:
                out[s] = maps
            else:
                callback(s, maps)
                del maps
        return out

    def describe(self) -> Dict[str, object]:
        cfg_note = "tiny random-init miniature (CPU structure test)" if self.tiny else REPO_ID
        return {
            "model": "ltx25_22b" if not self.tiny else "ltx25_tiny",
            "source": cfg_note,
            "transformer_file": None if self.tiny else str(TRANSFORMER_PATH),
            "transformer_bytes": None if self.tiny else TRANSFORMER_BYTES,
            "transformer_sha256_hf_lfs": None if self.tiny else TRANSFORMER_SHA256,
            "vae_file": None if self.vae_path is None else str(self.vae_path),
            "ltx_core_commit": LTX_COMMIT,
            "build": ("LTXVideoOnlyModelConfigurator (video stream only)" if self.build_mode == "video_only"
                      else "LTXModelConfigurator (audio-video), audio=None"),
            "num_parameters_built": self.num_parameters,
            "num_blocks": self.n_blocks, "hidden_dim": self.hidden_dim, "hooked_blocks": list(self.blocks),
            "hook": "transformer_blocks[i] forward output[0].x (video TransformerArgs.x), before norm_out/proj_out",
            "tokens": "patch 1x1x1 on VAE latent (8x time, 32x space) -> (F, H/32, W/32) row-major (f h w)",
            "vae": "VideoEncoder fp32, per-channel normalised posterior mean (no sampling)",
            "frames": "T = 1 + 8k; latent frame 0 <-> clip frame 0, latent frame k>=1 <-> clip frames 8k-7..8k",
            "positions": "official VideoLatentTools(patch 1, causal_fix=True): pixel coords, time axis / fps",
            "keyframes_mask": "official: first latent frame marked -> learned keyframes_abs_pos_embedding added",
            "conditioning": "empty prompt '' via official PromptEncoder -> video_context [1,1024,4096] bf16 (cached); no CFG",
            "empty_prompt_ctx": self.ctx_meta,
            "audio": "None (no audio tokens; a2v cross-attention skipped) -- official with_audio=False path",
            "forward_process": "flow x_sigma=(1-sigma)x0+sigma*eps, sigma used directly (no shift); model t = 1000*sigma",
            "sigma_grid": [t / 1000 for t in SIGMA_T],
            "noise_seeds": list(self.noise_seeds),
            "noise": "per seed one CPU generator, latent frames drawn in order (wan_backbone.frame_sequential_noise)",
            "k_average": "fp32 token maps averaged over K before pooling; sigma=0 single forward",
            "precision": "transformer bf16 weights + bf16 activations (official, no autocast); VAE fp32; tokens fp32",
            "torch": torch.__version__,
            "load_seconds": self.load_seconds,
        }
