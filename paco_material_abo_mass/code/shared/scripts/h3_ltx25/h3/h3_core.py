"""MiniMax-H3 (H3-Base-FL2VA, diffusers root checkpoint) probe encoder shared by every board.

Protocol: H3 / LTX-2.5 probe plan v1.0, sections 3 and 9; checkpoint provenance in weights_manifest.json (this directory).
Only the model layer differs from the wan21_1p3b rows; data, frames, sigma grid, seeds, pooling and stores are the
boards' own (the drivers import them).

Model side (all fixed by the protocol, section 9):
  * weights: diffusers root ``transformer/`` (t2va/fl2va partition) bf16 (+ the fp32 modules diffusers keeps in fp32),
    ``vae/`` fp32 encoder only (decoder dropped after loading). One full copy per GPU.
  * text: 0 text rows (official tokenizer of "" -> []), token_refiner skipped when N_t = 0 (it only sees text rows).
  * audio rows: randn from an independent fixed CPU generator (AUDIO_SEED), audio timestep t_a = 0 (sigma_a = 1, the
    state of the official T2VA step 0); N_a = round(T_aligned / 24 * 40) per channel, 2 channels, channel-major.
  * video latent: VAE posterior mean, per-channel (z - latents_mean) / latents_std (vae/config.json); pixels in [0,1]
    normalised with ImageNet mean/std (official); spatial tiling on (official default).
  * frames: T = 1 -> spatial-only key-frame encode (1 latent frame); T > 1 -> last frame repeated up to 17n+5
    (-> 5n+2 latent frames); latent frames made only of padding frames are dropped before pooling (kept_latents).
  * noise: flow x_sigma = (1-sigma) x0 + sigma eps; network time t = 1 - sigma (t = 1 clean, unscaled, no shift);
    K = 4 seeds 1000..1003, frame-sequential CPU randn per seed (= wan_backbone.frame_sequential_noise rule, so the
    T = 1 noise equals latent frame 0 of every clip); sigma = 0 -> one noiseless forward. fp32 token maps are
    averaged over K inside one B*K forward, then pooled by the board's own code.
  * hook: output of ``transformer_blocks[i]`` (i = 0..49, before norm_out), video rows = the contiguous tail of the
    packed sequence ``[text | audio | video]``, frame-major then row-major -> [B, 5376, F, H/32, W/32] fp32.
  * optional precomputed AdaLN (default off): per block, the six modulation tables of the fixed (t_video, t_audio)
    sets are computed once with the real adaln_proj and the projection weights (13.0 B params) are dropped.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(os.environ["DATA_ROOT"])
REPO = Path(os.environ["PROBE_REPO"])
HF_REPO = "MiniMaxAI/MiniMax-H3"
REVISION = "42ed227ee7df40d41602854ae760620d6eb651fe"
SNAP = Path(os.environ["MODEL_ROOT"]) / "hub/models--MiniMaxAI--MiniMax-H3/snapshots" / REVISION
WEIGHTS_MANIFEST = REPO / "scripts/h3_ltx25/h3/weights_manifest.json"

N_BLOCKS = 50
HIDDEN = 5376
LATENT_CHANNELS = 24
VAE_SPATIAL = 16
PATCH = (1, 2, 2)
PIXEL_STRIDE = VAE_SPATIAL * PATCH[1]
CLIP_LENGTH = 17
LATENTS_PER_CHUNK = 5
FPS = 24.0
AUDIO_LATENTS_PER_SECOND = 40
AUDIO_CHANNELS = 2
AUDIO_LATENT_DIM = 32
TEXT_DIM = 5120
TAG_VIDEO, TAG_TEXT, TAG_AUDIO = 0, 1, 2
PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)

SIGMA_GRID = (0.0, 0.150, 0.255, 0.420, 0.671)
NOISE_SEEDS = (1000, 1001, 1002, 1003)
AUDIO_SEED = 7001
AUDIO_T = 0.0

TINY_TRANSFORMER = dict(num_attention_heads=2, attention_head_dim=32, hidden_size=64, num_layers=5,
                        num_refiner_layers=1, ffn_dim=128, in_channels=24, audio_in_channels=32, patch_size=(1, 2, 2),
                        text_dim=40, freq_dim=256, time_embed_hidden_dim=64, time_embed_dim=32, rope_freq_dim=4)
TINY_VAE = dict(block_out_channels=(16, 16, 16, 16, 16, 16), norm_num_groups=8, layers_per_block=1,
                decoder_num_layers=1, decoder_num_attention_heads=2, decoder_attention_head_dim=16)


def aligned_frames(t: int) -> int:
    """T = 1 stays 1 (key-frame path); else the next 17n+5 >= T (diffusers align_num_frames(T, 17, 5))."""
    t = int(t)
    if t < 1:
        raise ValueError(t)
    if t == 1:
        return 1
    while t % CLIP_LENGTH != LATENTS_PER_CHUNK:
        t += 1
    return t


def latent_count(t_aligned: int) -> int:
    """Latent frames of an aligned clip: 1 for T = 1, else 5n+2 (diffusers video_latent_num_frames)."""
    t = int(t_aligned)
    if t == 1:
        return 1
    if t % CLIP_LENGTH != LATENTS_PER_CHUNK:
        raise ValueError(f"{t} frames is not 17n+5")
    return (t - LATENTS_PER_CHUNK) // CLIP_LENGTH * LATENTS_PER_CHUNK + 2


def latent_groups(t_aligned: int) -> list[list[int]]:
    """Pixel frames (of the aligned clip) each latent frame encodes.

    Each 17-frame chunk c is encoded on its own (causal front pad 3): latent 5c <-> frame 17c, latent 5c+j (j >= 1)
    <-> frames 17c+4(j-1)+1 .. 17c+4j; the VAE drops the last 3 latents of the (padded) last chunk.
    """
    n = latent_count(t_aligned)
    if n == 1:
        return [[0]]
    out = []
    for f in range(n):
        c, j = divmod(f, LATENTS_PER_CHUNK)
        if j == 0:
            out.append([CLIP_LENGTH * c])
        else:
            out.append(list(range(CLIP_LENGTH * c + 4 * (j - 1) + 1, CLIP_LENGTH * c + 4 * j + 1)))
    return out


def kept_latents(t_real: int) -> list[int]:
    """Latent frames that contain >= 1 real (non-padding) frame: 1->[0], 17->0..4, 33->0..9, 65->0..19."""
    groups = latent_groups(aligned_frames(t_real))
    return [f for f, g in enumerate(groups) if g[0] < int(t_real)]


def kept_groups(t_real: int) -> list[list[int]]:
    """Pixel-frame groups of the kept latents (they cover frames 0..max, max >= T-1 when the last group straddles
    the real/pad boundary, e.g. 33 -> latent 9 = [30, 31, 32, 33] with frame 33 = repeat of 32)."""
    groups = latent_groups(aligned_frames(t_real))
    return [groups[f] for f in kept_latents(t_real)]


def frames_covered(t_real: int) -> int:
    """Number of (padded) frames 0..N-1 the kept groups cover exactly (pool.mask_weights needs a full cover)."""
    return max(max(g) for g in kept_groups(t_real)) + 1


def delta_split(t_real: int) -> tuple[list[int], list[int]]:
    """Genesis delta halves in pixel time (= pool.delta_split_wan semantics): skip latent 0 (the single first
    frame), early = kept latents whose frames all lie in 1..(T-1)/2, late = the remaining kept latents.
    33 frames -> early 1..4 (frames 1-16), late 5..9 (frames 17-33*) = wan early 1..4 (1-16) / late 5..8 (17-32);
    17 frames -> early 1..2, late 3..4 (identical to wan)."""
    half = (int(t_real) - 1) / 2.0
    groups = kept_groups(t_real)
    early = [f for f in range(1, len(groups)) if max(groups[f]) <= half]
    late = [f for f in range(1, len(groups)) if f not in early]
    if not early or not late:
        raise ValueError(f"delta split undefined for T={t_real}")
    return early, late


def pad_last(x: torch.Tensor, t_aligned: int, dim: int) -> torch.Tensor:
    """Repeat the last frame along ``dim`` up to ``t_aligned`` frames (= the VAE's own tail padding rule)."""
    t = x.shape[dim]
    if t_aligned < t:
        raise ValueError((t, t_aligned))
    if t_aligned == t:
        return x
    last = x.narrow(dim, t - 1, 1)
    reps = [1] * x.dim()
    reps[dim] = t_aligned - t
    return torch.cat([x, last.repeat(*reps)], dim=dim)


def audio_latents_per_channel(t_aligned: int) -> int:
    """diffusers audio_latent_num_frames(T, fps=24, 40/s) = round(T / 24 * 40)."""
    return int(round(int(t_aligned) / FPS * AUDIO_LATENTS_PER_SECOND))


def frame_sequential_noise(seeds: Sequence[int], channels: int, num_latent_frames: int, h: int, w: int) -> torch.Tensor:
    """[K, C, F, h, w] fixed noise, frame by frame from one CPU generator per seed (the wan_backbone rule:
    latent frame 0 is bit-identical to the single-frame draw randn((1, C, 1, h, w)) for every clip length)."""
    out = []
    for seed in seeds:
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        frames = [torch.randn((1, int(channels), 1, int(h), int(w)), generator=g, dtype=torch.float32)
                  for _ in range(int(num_latent_frames))]
        out.append(torch.cat(frames, dim=2))
    return torch.cat(out, 0)


def audio_noise(n_rows: int, seed: int = AUDIO_SEED) -> torch.Tensor:
    """[n_rows, 32] audio noise rows (channel-major), independent CPU generator."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn((int(n_rows), AUDIO_LATENT_DIM), generator=g, dtype=torch.float32)


def patchify(lat: torch.Tensor) -> torch.Tensor:
    """[B, 24, F, h, w] -> [B, F*(h/2)*(w/2), 96] rows, frame-major / row-major (= diffusers patchify_video_latents,
    batch kept)."""
    b, c, f, h, w = lat.shape
    x = lat.reshape(b, c, f, 1, h // 2, 2, w // 2, 2).permute(0, 2, 4, 6, 1, 3, 5, 7)
    return x.reshape(b, f * (h // 2) * (w // 2), c * 4).contiguous()


def unpatchify(rows: torch.Tensor, f: int, gh: int, gw: int, c: int = LATENT_CHANNELS) -> torch.Tensor:
    """Inverse of :func:`patchify`: [B, N, 96] -> [B, 24, F, 2gh, 2gw]."""
    b = rows.shape[0]
    x = rows.reshape(b, f, gh, gw, c, 1, 2, 2).permute(0, 4, 1, 5, 2, 6, 3, 7)
    return x.reshape(b, c, f, gh * 2, gw * 2).contiguous()


FP16_SCALES = Path(__file__).resolve().parent / "h3_fp16_scales.json"
FP16_MAX = 65504.0
FP16_RULE = "stored_fp16 = fp16(z * 2**-k[block]); z = stored * 2**k[block] (fixed per block, h3_fp16_scales.json)"


def fp16_exponents(n_blocks: int, tiny: bool = False) -> list[int]:
    """Fixed per-block exponents k for the fp16 stores (h3_fp16_calib.py); tiny model -> all 0."""
    if tiny:
        return [0] * int(n_blocks)
    if not FP16_SCALES.exists():
        raise FileNotFoundError(f"{FP16_SCALES} missing: run h3_fp16_calib.py first (fp16 overflow otherwise)")
    k = [int(v) for v in json.loads(FP16_SCALES.read_text())["k"]]
    if len(k) != n_blocks:
        raise ValueError(f"{FP16_SCALES}: {len(k)} exponents for {n_blocks} blocks")
    return k


def to_fp16_scaled(z: torch.Tensor, k: int, what: str = "") -> torch.Tensor:
    """fp32 -> fp16 of z * 2**-k on the same device; raises instead of writing inf."""
    y = z.float() * (2.0 ** -int(k))
    m = float(y.abs().max()) if y.numel() else 0.0
    if not math.isfinite(m) or m >= FP16_MAX:
        raise OverflowError(f"{what}: |z|*2^-{k} = {m:.4g} exceeds fp16 range; recalibrate h3_fp16_scales.json")
    return y.to(torch.float16)


def file_sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for part in iter(lambda: fh.read(8 << 20), b""):
            h.update(part)
    return h.hexdigest()


def weights_info(check_local: bool = False) -> dict:
    """Checkpoint provenance: remote LFS sha256 of the transformer/ + vae/ files (from the HF API listing; same values
    in weights_manifest.json).  Deterministic (goes into protocol files); ``check_local`` adds size checks."""
    info = {"repo": HF_REPO, "revision": REVISION}
    src = WEIGHTS_MANIFEST.parent / "work/siblings.json"
    if not src.exists():
        src = WEIGHTS_MANIFEST
    try:
        files = json.loads(src.read_text())["files"]
        sel, local = {}, {}
        for f in files:
            p = f.get("path")
            if isinstance(p, str) and p.startswith(("transformer/", "vae/")) and f.get("lfs_sha256"):
                sel[p] = f["lfs_sha256"]
                if check_local:
                    lp = SNAP / p
                    size = f.get("size", f.get("remote_size"))
                    local[p] = bool(lp.exists() and lp.stat().st_size == size)
        info["lfs_sha256"] = dict(sorted(sel.items()))
        if check_local:
            info["local_size_ok"] = local
    except Exception as e:
        info["error"] = repr(e)
    return info


def transformer_complete(snap: Path = SNAP) -> tuple[bool, str]:
    """All shards listed in transformer/diffusion_pytorch_model.safetensors.index.json exist (ls -lL style check)."""
    idx = snap / "transformer/diffusion_pytorch_model.safetensors.index.json"
    if not idx.exists():
        return False, "no index"
    shards = sorted(set(json.loads(idx.read_text())["weight_map"].values()))
    missing = [s for s in shards if not (snap / "transformer" / s).exists()]
    if missing:
        return False, f"missing {len(missing)}/{len(shards)} shards"
    total = sum((snap / "transformer" / s).stat().st_size for s in shards)
    return True, f"{len(shards)} shards {total / 1e9:.3f} GB"


class _CachedAdaLN(nn.Module):
    """Replaces one block's ``adaln_proj``: returns the six cached tables for the current timestep set."""

    def __init__(self, state: dict, block_index: int):
        super().__init__()
        self.state = state
        self.block_index = block_index
        self.tables: dict = {}

    def forward(self, temb: torch.Tensor):
        key = self.state.get("key")
        if key not in self.tables:
            raise KeyError(f"block {self.block_index}: AdaLN table for timesteps {key} was not precomputed")
        return self.tables[key]


class _SkipEmptyRefiner(nn.Module):
    """token_refiner wrapper: identity on an empty text stream (N_t = 0; mathematically exact), else the original."""

    def __init__(self, orig: nn.Module):
        super().__init__()
        self.orig = orig

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[1] == 0:
            return hidden_states
        return self.orig(hidden_states)


class H3Encoder:
    """One frozen MiniMax-H3 copy on one device.

    Main entry points:
      * :meth:`encode`  pixels [B,3,T,H,W] in [0,1] (T = 1 or 17n+5) -> normalised posterior-mean latents fp32;
      * :meth:`forward` noisy latents [N,24,F,h,w] at one sigma -> per-block video token maps via a callback
        (optionally K-averaged in groups of ``k_group`` consecutive batch items) and the velocity prediction;
      * :meth:`run`     pixels [B,3,T,S,S] (any T; padded here) -> per (sigma, block) K-averaged maps of the kept
        latent frames, through ``callback(sigma, block, z [B,C,F_kept,gh,gw])``; optional flow surprise.
    """

    def __init__(self, device: str = "cuda:0", snap: Path | str = SNAP, tiny: bool = False,
                 precompute_adaln: bool = False, text_embeds: torch.Tensor | None = None,
                 audio_rows: bool = True, noise_seeds: Sequence[int] = NOISE_SEEDS, audio_seed: int = AUDIO_SEED,
                 attention_backend: str | None = None, load_vae: bool = True):
        from diffusers import AutoencoderKLMiniMaxH3, MiniMaxH3Transformer3DModel

        self.device = torch.device(device)
        self.snap = Path(snap)
        self.tiny = bool(tiny)
        self.noise_seeds = tuple(int(s) for s in noise_seeds)
        self.audio_seed = int(audio_seed)
        self.audio_rows = bool(audio_rows)
        self._layout_cache: dict = {}
        self._noise_cache: dict = {}
        self._adaln_state: dict = {"key": None}
        self.adaln_precomputed = False
        self.n_forwards = 0
        if tiny:
            torch.manual_seed(0)
            tr = MiniMaxH3Transformer3DModel(**TINY_TRANSFORMER).eval()
            self.transformer = tr.to(self.device)
            self.vae = AutoencoderKLMiniMaxH3(**TINY_VAE).eval().to(self.device) if load_vae else None
            self.latents_mean = torch.zeros(LATENT_CHANNELS)
            self.latents_std = torch.ones(LATENT_CHANNELS)
        else:
            ok, msg = transformer_complete(self.snap)
            if not ok:
                raise FileNotFoundError(f"H3 transformer weights incomplete under {self.snap}: {msg}")
            try:
                tr = MiniMaxH3Transformer3DModel.from_pretrained(self.snap, subfolder="transformer",
                                                                 torch_dtype=torch.bfloat16,
                                                                 device_map={"": str(self.device)})
            except Exception as e:
                print(f"[h3_core] device_map load failed ({type(e).__name__}: {e}); loading on CPU then .to()", flush=True)
                tr = MiniMaxH3Transformer3DModel.from_pretrained(self.snap, subfolder="transformer",
                                                                 torch_dtype=torch.bfloat16)
                tr = tr.to(self.device)
            self.transformer = tr.eval()
            if load_vae:
                vae = AutoencoderKLMiniMaxH3.from_pretrained(self.snap, subfolder="vae").eval()
                vae.decoder = None
                gc.collect()
                self.vae = vae.to(self.device)
            else:
                self.vae = None
            cfg = json.loads((self.snap / "vae/config.json").read_text())
            self.latents_mean = torch.tensor(cfg["latents_mean"], dtype=torch.float32)
            self.latents_std = torch.tensor(cfg["latents_std"], dtype=torch.float32)
        for p in self.transformer.parameters():
            p.requires_grad_(False)
        if self.vae is not None:
            for p in self.vae.parameters():
                p.requires_grad_(False)
        if attention_backend:
            self.transformer.set_attention_backend(attention_backend)
        self.attention_backend = attention_backend or "diffusers default dispatch (native SDPA)"
        cfg = self.transformer.config
        self.n_blocks = int(cfg.num_layers)
        self.hidden = int(cfg.hidden_size)
        self.text_dim = int(cfg.text_dim)
        self.block_dtype = next(self.transformer.transformer_blocks[0].parameters()).dtype
        self.transformer.token_refiner = _SkipEmptyRefiner(self.transformer.token_refiner)
        if text_embeds is None:
            self.text_embeds = torch.zeros((1, 0, self.text_dim), dtype=torch.float32)
        else:
            te = torch.as_tensor(text_embeds, dtype=torch.float32)
            self.text_embeds = te[None] if te.dim() == 2 else te
            if self.text_embeds.shape[-1] != self.text_dim:
                raise ValueError(f"text_embeds dim {self.text_embeds.shape[-1]} != {self.text_dim}")
        self.n_text = int(self.text_embeds.shape[1])
        self._lm = self.latents_mean.to(self.device).view(1, -1, 1, 1, 1)
        self._ls = self.latents_std.to(self.device).view(1, -1, 1, 1, 1)
        self._pm = torch.tensor(PIXEL_MEAN, device=self.device).view(1, 3, 1, 1, 1)
        self._ps = torch.tensor(PIXEL_STD, device=self.device).view(1, 3, 1, 1, 1)
        if precompute_adaln:
            self.precompute_adaln()

    @torch.no_grad()
    def encode(self, x01: torch.Tensor, per_item: bool = True) -> torch.Tensor:
        """[B, 3, T, H, W] in [0,1] (T = 1 or 17n+5; H, W multiples of 32) -> [B, 24, F, H/16, W/16] fp32."""
        if self.vae is None:
            raise RuntimeError("VAE not loaded")
        if x01.dim() != 5 or x01.shape[1] != 3:
            raise ValueError(f"x01 must be [B,3,T,H,W], got {tuple(x01.shape)}")
        t, h, w = x01.shape[2:]
        if t != 1 and t % CLIP_LENGTH != LATENTS_PER_CHUNK:
            raise ValueError(f"T={t} must be 1 or 17n+5 (pad with pad_last first)")
        if h % PIXEL_STRIDE or w % PIXEL_STRIDE:
            raise ValueError(f"H, W must be multiples of {PIXEL_STRIDE}, got {h}x{w}")
        x = (x01.to(self.device, torch.float32) - self._pm) / self._ps
        items = x.split(1) if per_item else [x]
        lat = torch.cat([self.vae.encode(xi).latent_dist.mean for xi in items], 0)
        return ((lat.to(torch.float32) - self._lm) / self._ls).contiguous()

    def layout(self, f: int, lh: int, lw: int, t_aligned: int) -> dict:
        """Packed [text | audio | video] layout for F latent frames on an lh x lw latent grid (cached)."""
        from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep

        key = (int(f), int(lh), int(lw), int(t_aligned), self.n_text, self.audio_rows)
        if key in self._layout_cache:
            return self._layout_cache[key]
        n_a = audio_latents_per_channel(t_aligned) if self.audio_rows else 0
        tags = torch.full((self.n_text,), TAG_TEXT, dtype=torch.long)
        pos, ttags, vid, aud, txt, ncv, nca = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
            tags, int(f), int(lh), int(lw), n_a, PATCH, AUDIO_CHANNELS, TAG_AUDIO, TAG_VIDEO, ())
        s = int(pos.shape[0])
        video_start = int(vid[0])
        if not torch.equal(vid, torch.arange(video_start, s)):
            raise RuntimeError("video rows are not the contiguous tail of the packed sequence")
        lay = dict(position_ids=pos.to(self.device), token_tags=ttags.to(self.device), video_indices=vid.to(self.device),
                   audio_indices=aud.to(self.device), text_indices=txt.to(self.device), video_start=video_start,
                   seq_len=s, n_audio_per_channel=n_a, n_audio_rows=int(aud.numel()), n_video_rows=int(vid.numel()),
                   f=int(f), gh=int(lh) // 2, gw=int(lw) // 2, t_aligned=int(t_aligned))
        self._layout_cache[key] = lay
        return lay

    def row_timesteps(self, lay: dict, sigma: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Distinct timesteps (sorted) and per-row indices: video rows (and text rows) t = 1-sigma, audio t = 0."""
        from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3SetTimestepsStep

        tv = 1.0 - float(sigma)
        ts, tidx = MiniMaxH3SetTimestepsStep.build_row_timesteps(
            lay["video_indices"].cpu(), lay["audio_indices"].cpu(), 0, 0, self.n_text, tv, AUDIO_T, tv, 1.0)
        return ts.to(self.device), tidx.to(self.device)

    def video_noise(self, f: int, h: int, w: int) -> torch.Tensor:
        key = ("v", f, h, w, self.noise_seeds)
        if key not in self._noise_cache:
            self._noise_cache[key] = frame_sequential_noise(self.noise_seeds, LATENT_CHANNELS, f, h, w).to(self.device)
        return self._noise_cache[key]

    def _audio(self, n_rows: int) -> torch.Tensor:
        key = ("a", n_rows, self.audio_seed)
        if key not in self._noise_cache:
            self._noise_cache[key] = audio_noise(n_rows, self.audio_seed).to(self.device)
        return self._noise_cache[key]

    @torch.no_grad()
    def precompute_adaln(self, sigmas: Sequence[float] = SIGMA_GRID, drop_weights: bool = True) -> dict:
        """Cache each block's six AdaLN tables for the (t_video = 1-sigma, t_audio = 0) sets, then (optionally) drop
        the adaln_proj weights.  Uses the real projection on the same device / dtype as the original forward."""
        tr = self.transformer
        state = self._adaln_state
        mods = []
        for i, blk in enumerate(tr.transformer_blocks):
            if isinstance(blk.adaln_proj, _CachedAdaLN):
                mods.append(blk.adaln_proj)
                continue
            mods.append(_CachedAdaLN(state, i))
        dummy = self.layout(1, 2, 2, 1)
        for s in sigmas:
            ts, _ = self.row_timesteps(dummy, s)
            key = tuple(round(float(v), 7) for v in ts.tolist())
            temb = tr.time_embedder(tr.time_proj(ts).to(next(tr.time_embedder.parameters()).dtype))
            for blk, m in zip(tr.transformer_blocks, mods):
                orig = blk.adaln_proj
                if isinstance(orig, _CachedAdaLN):
                    raise RuntimeError("adaln weights already dropped; precompute every sigma before dropping")
                m.tables[key] = tuple(t.clone() for t in orig(temb))
        before = sum(p.numel() for p in tr.parameters())
        if drop_weights:
            for blk, m in zip(tr.transformer_blocks, mods):
                blk.adaln_proj = m
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            self.adaln_precomputed = True
        after = sum(p.numel() for p in tr.parameters())
        return {"sigmas": list(sigmas), "params_before": before, "params_after": after, "dropped": bool(drop_weights)}

    @torch.no_grad()
    def forward(self, lat_in: torch.Tensor, sigma: float, t_aligned: int, blocks: Sequence[int] | None = None,
                on_block: Callable[[int, torch.Tensor], None] | None = None, k_group: int = 1,
                keep: Sequence[int] | None = None, collect: bool = False) -> dict:
        """lat_in [N, 24, F, h, w] (already noised); one forward at ``sigma``.

        ``on_block(i, z)``: z = block i's video tokens, fp32, [N/k_group, C, F', gh, gw] (mean over each group of
        ``k_group`` consecutive items, F' = ``keep`` latent frames).  ``collect=True`` also returns {i: z}.
        Returns {"velocity": [N, 24, F, h, w] fp32 (data direction: x0 = x_sigma + sigma * v), "maps": ..., "layout"}.
        """
        n, c, f, h, w = lat_in.shape
        lay = self.layout(f, h, w, t_aligned)
        ts, tidx = self.row_timesteps(lay, sigma)
        self._adaln_state["key"] = tuple(round(float(v), 7) for v in ts.tolist())
        blocks = list(range(self.n_blocks)) if blocks is None else [int(b) for b in blocks]
        keep_idx = None if keep is None else torch.as_tensor(list(keep), device=self.device, dtype=torch.long)
        vs, gh, gw = lay["video_start"], lay["gh"], lay["gw"]
        if n % k_group:
            raise ValueError(f"batch {n} not divisible by k_group {k_group}")
        maps: dict = {}

        def make_hook(i):
            def hook(_m, _inp, out):
                tok = out[:, vs:]
                z = tok.float().reshape(n // k_group, k_group, f, gh, gw, tok.shape[-1]).mean(1)
                if keep_idx is not None:
                    z = z.index_select(1, keep_idx)
                z = z.permute(0, 4, 1, 2, 3).contiguous()
                if on_block is not None:
                    on_block(i, z)
                if collect:
                    maps[i] = z
            return hook

        handles = [self.transformer.transformer_blocks[i].register_forward_hook(make_hook(i)) for i in blocks]
        try:
            rows = patchify(lat_in.to(self.device, torch.float32))
            if self.audio_rows:
                arows = self._audio(lay["n_audio_rows"])[None].expand(n, -1, -1)
            else:
                arows = torch.zeros((n, 0, AUDIO_LATENT_DIM), device=self.device)
            enc = self.text_embeds.to(self.device).expand(n, -1, -1)
            out = self.transformer(hidden_states=rows, audio_hidden_states=arows, encoder_hidden_states=enc,
                                   timestep=ts, timestep_indices=tidx, token_tags=lay["token_tags"],
                                   position_ids=lay["position_ids"], video_indices=lay["video_indices"],
                                   audio_indices=lay["audio_indices"], text_indices=lay["text_indices"],
                                   return_dict=False)
        finally:
            for hd in handles:
                hd.remove()
        self.n_forwards += 1
        vel = unpatchify(out[0].float(), f, gh, gw)
        return {"velocity": vel, "maps": maps, "layout": lay, "timesteps": ts.tolist()}

    @torch.no_grad()
    def run(self, x01: torch.Tensor, sigmas: Sequence[float] = SIGMA_GRID, blocks: Sequence[int] | None = None,
            callback: Callable[[float, int, torch.Tensor], None] | None = None, surprise: bool = False,
            latents: torch.Tensor | None = None) -> dict:
        """x01 [B, 3, T, S, S] in [0,1], any T >= 1 (padded to 17n+5 by repeating the last frame).

        For every sigma: sigma = 0 -> one forward (B items); else B*K items (K seeds) with fp32 maps averaged over
        K.  ``callback(sigma, i, z [B, C, F_kept, gh, gw])`` per block.  ``surprise=True`` adds per-sigma
        ``[B, K, F_kept]`` fp32 MSE(velocity, x0 - eps) over (C, h, w) (zeros for sigma = 0).
        Returns {"latents", "kept", "t_aligned", "surprise", "layout"}.
        """
        b, _, t = x01.shape[:3]
        ta = aligned_frames(t)
        kept = kept_latents(t)
        if latents is None:
            latents = self.encode(pad_last(x01, ta, dim=2))
        _, c, f, h, w = latents.shape
        if f != latent_count(ta):
            raise RuntimeError(f"VAE gave {f} latent frames, expected {latent_count(ta)} for {ta} frames")
        k = len(self.noise_seeds)
        out = {"latents": latents, "kept": kept, "t_aligned": ta, "surprise": {}, "layout": None}
        kept_t = torch.as_tensor(kept, device=self.device)
        for s in sigmas:
            s = float(s)
            cb = None if callback is None else (lambda i, z, s=s: callback(s, i, z))
            if s == 0.0:
                r = self.forward(latents, 0.0, ta, blocks, cb, k_group=1, keep=kept)
                if surprise:
                    out["surprise"][s] = torch.zeros((b, k, len(kept)), dtype=torch.float32)
            else:
                eps = self.video_noise(f, h, w)
                x0 = latents[:, None].expand(b, k, c, f, h, w)
                xs = ((1.0 - s) * x0 + s * eps[None].expand(b, k, c, f, h, w)).reshape(b * k, c, f, h, w)
                r = self.forward(xs.contiguous(), s, ta, blocks, cb, k_group=k, keep=kept)
                if surprise:
                    target = (x0 - eps[None]).reshape(b * k, c, f, h, w)
                    mse = (r["velocity"] - target).square().mean(dim=(1, 3, 4)).reshape(b, k, f)
                    out["surprise"][s] = mse.index_select(2, kept_t).float().cpu()
                del xs, x0
            out["layout"] = {kk: vv for kk, vv in r["layout"].items() if not isinstance(vv, torch.Tensor)}
            del r
        return out

    def describe(self) -> dict:
        return {
            "model": "MiniMax-H3 (H3-Base-FL2VA), diffusers root transformer/ (t2va/fl2va partition) + vae/",
            "weights": weights_info() if not self.tiny else {"tiny_random": TINY_TRANSFORMER, "tiny_vae": TINY_VAE},
            "dtype": f"transformer {self.block_dtype} weights (diffusers _keep_in_fp32_modules fp32), no autocast; "
                     "VAE encoder fp32 (cuDNN TF32 default); hook outputs -> fp32 before K-mean / pooling",
            "n_blocks": self.n_blocks, "hidden": self.hidden,
            "hook": "transformer_blocks[i] output (before norm_out), video rows = packed-sequence tail [video_start:], "
                    "frame-major / row-major -> [B, C, F, H/32, W/32]",
            "layout": "[text (N_t) | audio (2 ch x N_a, channel-major) | video] (MiniMaxH3PrepareLayoutStep."
                      "build_packed_sequence, t2va, no keyframe rows)",
            "text": f"{self.n_text} text rows" + (" (empty prompt: official tokenizer('') = [], token_refiner skipped)"
                                                 if self.n_text == 0 else " (cached Qwen3-VL hidden_states[50])"),
            "audio": (f"randn rows, independent CPU generator seed {self.audio_seed}, shared across clips/sigma/K; "
                      f"audio t = {AUDIO_T} (sigma_a = 1); N_a = round(T_aligned/24*40) per channel x 2 channels")
            if self.audio_rows else "no audio rows (sensitivity control)",
            "pixels": "x01 -> (x01 - ImageNet mean) / ImageNet std; VAE spatial tiling on (official default); "
                      "per-item encode (batch-invariant)",
            "latents": "VAE posterior mean, (z - latents_mean) / latents_std (vae/config.json)",
            "frames": "T=1 -> spatial-only key-frame encode (1 latent); T>1 -> last frame repeated to 17n+5 "
                      "(5n+2 latents), latent frames made only of padding frames dropped before pooling",
            "noise": "flow x = (1-s) x0 + s eps; network t = 1 - s (t=1 clean, unscaled, no shift); K seeds "
                     f"{list(self.noise_seeds)} frame-sequential CPU randn (wan_backbone rule); s=0 single forward; "
                     "fp32 maps K-averaged inside one B*K forward",
            "sigma_to_t": {f"{s:.3f}": round(1.0 - s, 6) for s in SIGMA_GRID},
            "velocity_convention": "transformer output points to data: x0 = x_s + s * v, i.e. v = x0 - eps",
            "adaln": "precomputed tables, adaln_proj weights dropped" if self.adaln_precomputed else "original adaln_proj",
            "attention_backend": self.attention_backend,
            "fps_note": "H3 has no fps input; rotary/audio clock fixed at the official 24 fps (5/3 per 1/4 latent)",
            "torch": torch.__version__,
        }


def diffusers_version() -> str:
    import diffusers

    return diffusers.__version__


def code_sha(files: Sequence[str | Path]) -> dict:
    out = {}
    for p in files:
        p = Path(p)
        if p.is_file():
            out[str(p.relative_to(REPO)) if str(p).startswith(str(REPO)) else str(p)] = file_sha(p)
    return out


def pid_file(task: str) -> Path:
    d = Path(os.environ["OUTPUT_ROOT"]) / "logs/h3_ltx25/pids"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"minimax_h3_{task}.pid"
    cmd = Path(f"/proc/{os.getpid()}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    p.write_text(f"{os.getpid()}\n{cmd}\n")
    return p


class StopFlag:
    """SIGTERM/SIGINT -> set a flag; drivers finish the current unit (episode / clip / part) and exit."""

    def __init__(self):
        import signal

        self.requested = False
        self.signal = None
        signal.signal(signal.SIGTERM, self._h)
        signal.signal(signal.SIGINT, self._h)

    def _h(self, signum, _frame):
        self.requested, self.signal = True, signum
        print(f"[h3] signal {signum}: finishing the current unit, then exit", flush=True)


def atomic_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str))
    os.replace(tmp, path)


def write_protocol_json(path: Path, obj: dict) -> str:
    """protocol.json: write once, afterwards must be identical (no silent protocol change). Returns sha256[:12]."""
    path = Path(path)
    canon = json.loads(json.dumps(obj, default=str))
    if path.exists():
        old = json.loads(path.read_text())
        if old != canon:
            raise RuntimeError(f"{path} exists with a different protocol; use a new output dir")
    else:
        atomic_json(path, canon)
    return hashlib.sha1(json.dumps(canon, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]


def base_protocol(board: str, frames: dict, sigmas: Sequence[float], blocks: Sequence[int], extra: dict | None = None,
                  tiny: bool = False) -> dict:
    """Common protocol fields (frames / padding / sigma / fps / seeds) for every board's protocol.json."""
    p = {
        "row": "minimax_h3" if not tiny else "minimax_h3_tiny", "board": board, "component": "minimax_h3_probe",
        "plan": "H3 / LTX-2.5 probe plan v1.0, sections 3 and 9",
        "checkpoint": {"repo": HF_REPO, "revision": REVISION, "partition": "transformer/ (t2va/fl2va) + vae/"}
        if not tiny else {"tiny_random": True},
        "frames": frames, "sigma_grid": [float(s) for s in sigmas],
        "sigma_to_network_t": {f"{float(s):.3f}": round(1.0 - float(s), 6) for s in sigmas},
        "noise_seeds": list(NOISE_SEEDS), "noise_k": len(NOISE_SEEDS),
        "noise_draw": "per seed CPU Generator.manual_seed(seed), frame-sequential randn((1,24,1,h,w)) (wan rule), "
                      "shared across clips; sigma=0 single forward; fp32 maps K-averaged",
        "audio": {"rows": "randn", "seed": AUDIO_SEED, "t_audio": AUDIO_T, "per_channel": "round(T_aligned/24*40)",
                  "channels": AUDIO_CHANNELS},
        "text": "0 rows (empty prompt), token_refiner skipped",
        "fps": "no fps input in H3; official 24 fps clock for rotary time / audio latent count",
        "blocks": [int(b) for b in blocks], "hook": "transformer_blocks[i] output, video tail rows",
        "dtype": "bf16 transformer weights (+fp32 kept modules), fp32 VAE encoder, fp32 maps",
        "latent": "VAE posterior mean, per-channel (z-mean)/std", "pixel_norm": "ImageNet mean/std on [0,1]",
        "token_grid": "H/32 x W/32 per latent frame", "diffusers": diffusers_version(),
    }
    p.update(extra or {})
    return p
