"""WoW-1-Wan-1.3B features with a zero mask and a fixed, image-independent padding latent."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from mass_probe.features.diffusion_backbone import NOISE_SEEDS, layer_key
from mass_probe.features.wan_backbone import (
    _WAN13,
    WAN_POSITIONS,
    WanFeatureExtractor,
)
from mass_probe.paths import PROJECT_ROOT, hf_snapshot

__all__ = [
    "WOW_REPO_ID",
    "WOW_REVISION",
    "WOW_SPECS",
    "WOW_Y_MODES",
    "WowFeatureExtractor",
    "WowModelSpec",
    "build_condition_y",
    "convert_wan_official_to_diffusers",
    "load_official_state_dict",
    "prepare_converted_dir",
]

WOW_REPO_ID = "X-Humanoid/WoW-1-Wan-1.3B-2M"
WOW_REVISION = "2a35e8dd9c17e83fa7eabcb15d79bf26da9cdb17"
WOW_SNAPSHOT = hf_snapshot("models--X-Humanoid--WoW-1-Wan-1.3B-2M", WOW_REVISION)
WOW_PT = f"{WOW_SNAPSHOT}/WoW_video_dit.pt"
WOW_SAFETENSORS = f"{WOW_SNAPSHOT}/diffusion_pytorch_model.safetensors"
CONVERTED_ROOT = PROJECT_ROOT / "cache" / "hf" / "converted"
WOW_Y_MODES: tuple[str, ...] = ("mask0",)
WOW_PAD_FRAMES = 81
WOW_MASK_CHANNELS = 4

_TOP_RENAME = {
    "patch_embedding.weight": "patch_embedding.weight",
    "patch_embedding.bias": "patch_embedding.bias",
    "text_embedding.0.weight": "condition_embedder.text_embedder.linear_1.weight",
    "text_embedding.0.bias": "condition_embedder.text_embedder.linear_1.bias",
    "text_embedding.2.weight": "condition_embedder.text_embedder.linear_2.weight",
    "text_embedding.2.bias": "condition_embedder.text_embedder.linear_2.bias",
    "time_embedding.0.weight": "condition_embedder.time_embedder.linear_1.weight",
    "time_embedding.0.bias": "condition_embedder.time_embedder.linear_1.bias",
    "time_embedding.2.weight": "condition_embedder.time_embedder.linear_2.weight",
    "time_embedding.2.bias": "condition_embedder.time_embedder.linear_2.bias",
    "time_projection.1.weight": "condition_embedder.time_proj.weight",
    "time_projection.1.bias": "condition_embedder.time_proj.bias",
    "head.modulation": "scale_shift_table",
    "head.head.weight": "proj_out.weight",
    "head.head.bias": "proj_out.bias",
    "img_emb.proj.0.weight": "condition_embedder.image_embedder.norm1.weight",
    "img_emb.proj.0.bias": "condition_embedder.image_embedder.norm1.bias",
    "img_emb.proj.1.weight": "condition_embedder.image_embedder.ff.net.0.proj.weight",
    "img_emb.proj.1.bias": "condition_embedder.image_embedder.ff.net.0.proj.bias",
    "img_emb.proj.3.weight": "condition_embedder.image_embedder.ff.net.2.weight",
    "img_emb.proj.3.bias": "condition_embedder.image_embedder.ff.net.2.bias",
    "img_emb.proj.4.weight": "condition_embedder.image_embedder.norm2.weight",
    "img_emb.proj.4.bias": "condition_embedder.image_embedder.norm2.bias",
}
_BLOCK_RENAME = {
    "modulation": "scale_shift_table",
    "self_attn.q": "attn1.to_q", "self_attn.k": "attn1.to_k", "self_attn.v": "attn1.to_v",
    "self_attn.o": "attn1.to_out.0", "self_attn.norm_q": "attn1.norm_q", "self_attn.norm_k": "attn1.norm_k",
    "cross_attn.q": "attn2.to_q", "cross_attn.k": "attn2.to_k", "cross_attn.v": "attn2.to_v",
    "cross_attn.o": "attn2.to_out.0", "cross_attn.norm_q": "attn2.norm_q", "cross_attn.norm_k": "attn2.norm_k",
    "cross_attn.k_img": "attn2.add_k_proj", "cross_attn.v_img": "attn2.add_v_proj",
    "cross_attn.norm_k_img": "attn2.norm_added_k",
    "norm3": "norm2",
    "ffn.0": "ffn.net.0.proj", "ffn.2": "ffn.net.2",
}
_BLOCK_RE = re.compile(r"^blocks\.(\d+)\.(.+?)(\.weight|\.bias)?$")
_STRIP_PREFIXES = ("pipe.dit.", "module.", "model.", "dit.")


def convert_wan_official_to_diffusers(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Rename an official-layout Wan DiT state dict to ``WanTransformer3DModel`` names (values untouched).

    Raises ``KeyError`` on any name it does not know (no silent drops).
    """
    out: dict[str, torch.Tensor] = {}
    for name, v in state.items():
        k = name
        for p in _STRIP_PREFIXES:
            k = k.removeprefix(p)
        if k in _TOP_RENAME:
            new = _TOP_RENAME[k]
        else:
            m = _BLOCK_RE.match(k)
            if not m or m.group(2) not in _BLOCK_RENAME:
                raise KeyError(f"unmapped official Wan key {name!r}")
            new = f"blocks.{m.group(1)}.{_BLOCK_RENAME[m.group(2)]}{m.group(3) or ''}"
        if new in out:
            raise KeyError(f"duplicate target {new!r} (from {name!r})")
        out[new] = v
    return out


def load_official_state_dict(path: str | Path) -> dict[str, torch.Tensor]:
    """Load an official-layout DiT file: ``.safetensors`` or the WoW DeepSpeed ``.pt`` (top-level tensors).

    For the DeepSpeed checkpoint only the top-level tensor entries are returned (= what
    ``wan_infer_demo_1.3B_i2v.py`` passes to ``load_state_dict(strict=False)``; the
    non-tensor metadata keys are ignored by that call).
    """
    p = Path(path)
    if p.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(p), device="cpu")
    sd = torch.load(str(p), map_location="cpu", mmap=True, weights_only=True)
    return {k: v for k, v in sd.items() if isinstance(v, torch.Tensor)}


def prepare_converted_dir(src: str | Path, out_dir: str | Path, base_dir: str | Path = _WAN13,
                          overwrite: bool = False) -> dict[str, object]:
    """Write ``out_dir/transformer`` (diffusers layout, source dtype) + symlink the rest of ``base_dir``.

    ``transformer/config.json`` = ``base_dir/transformer/config.json`` with ``in_channels``
    from the patch-embedding weight and ``out_channels`` fixed to 16 (diffusers defaults
    ``out_channels`` to ``in_channels``).  Returns a small report (key counts, dtype, sha).
    """
    from safetensors.torch import save_file

    out = Path(out_dir)
    base = Path(base_dir)
    tdir = out / "transformer"
    target = tdir / "diffusion_pytorch_model.safetensors"
    tdir.mkdir(parents=True, exist_ok=True)
    state = convert_wan_official_to_diffusers(load_official_state_dict(src))
    cfg = json.loads((base / "transformer" / "config.json").read_text())
    in_ch = int(state["patch_embedding.weight"].shape[1])
    cfg["in_channels"] = in_ch
    cfg["out_channels"] = 16
    cfg["_converted_from"] = str(src)
    if overwrite or not target.is_file():
        save_file({k: v.contiguous() for k, v in state.items()}, str(target), metadata={"format": "pt"})
    (tdir / "config.json").write_text(json.dumps(cfg, indent=2))
    for sub in ("vae", "scheduler", "tokenizer", "text_encoder", "model_index.json"):
        link = out / sub
        if not link.exists():
            link.symlink_to(base / sub)
    dtypes = sorted({str(v.dtype) for v in state.values()})
    return {"out_dir": str(out), "n_tensors": len(state), "in_channels": in_ch, "dtypes": dtypes,
            "n_params": int(sum(v.numel() for v in state.values())), "file": str(target)}


@dataclass(frozen=True)
class WowModelSpec:
    """Same attributes as ``WanModelSpec`` plus ``y_mode`` / provenance.

    ``weights_dir`` is the converted diffusers directory (transformer + symlinked
    VAE / text encoder of Wan2.1-T2V-1.3B-Diffusers).
    """

    name: str
    display: str
    arch: str
    repo_id: str
    weights_dir: str
    weights_dir_material: str
    approx_params_m: float
    mass_image_size: int = 256
    y_mode: str = "mask0"
    source_file: str = ""
    fp16_variant: bool = False
    hidden_dim: int = 1536

    @property
    def positions(self) -> tuple[str, ...]:
        return WAN_POSITIONS

    @property
    def family(self) -> str:
        return "diffusion"


_WOW_DIR = str(CONVERTED_ROOT / "wow_1p3b_2m_ptdit_diffusers")
_WOW_REPO = f"{WOW_REPO_ID}@{WOW_REVISION[:7]} WoW_video_dit.pt (DeepSpeed bf16) -> diffusers WanTransformer3DModel(in_channels=36)"
WOW_SPECS: dict[str, WowModelSpec] = {
    "wow_1p3b": WowModelSpec("wow_1p3b", "wow_1p3b", "wow", _WOW_REPO, _WOW_DIR, _WOW_DIR, 1419.1, 256,
                             "mask0", WOW_PT),
}


def build_condition_y(latents: torch.Tensor, y_mode: str, gray_latent: torch.Tensor | None = None) -> torch.Tensor | None:
    """Condition channels ``y [B, 20, F, h, w]`` for normalised latents ``[B, 16, F, h, w]`` (F = 1).

    Order = ``cat([mask(4), latent(16)])`` (``wan_video.py`` encode_image :219-227); for a
    single frame the 4 mask channels are the first pixel frame repeated 4x.
    """
    if y_mode != "mask0" or gray_latent is None:
        raise ValueError("Expected the unconditioned padding latent")
    b, c, f, h, w = latents.shape
    if f != 1:
        raise ValueError("WoW adapter is single-frame (F = 1)")
    mask = torch.zeros(b, WOW_MASK_CHANNELS, f, h, w, dtype=latents.dtype, device=latents.device)
    lat = gray_latent.to(latents).expand(b, c, f, h, w)
    return torch.cat([mask, lat], dim=1)


class WowFeatureExtractor(WanFeatureExtractor):
    """Append the WoW conditioning channels to the Wan transformer input."""

    def __init__(
        self,
        spec: WowModelSpec,
        task: str = "mass",
        device: str = "cuda:0",
        autocast_dtype: torch.dtype | None = torch.bfloat16,
        noise_seeds: Sequence[int] = NOISE_SEEDS,
        text_dtype: torch.dtype = torch.bfloat16,
        y_mode: str | None = None,
    ) -> None:
        if spec.arch != "wow":
            raise ValueError(f"WowFeatureExtractor needs arch 'wow', got {spec.arch!r}")
        if not (Path(spec.weights_dir) / "transformer" / "config.json").is_file():
            raise FileNotFoundError(f"{spec.weights_dir}: run prepare_converted_dir first (scripts/82 --prepare)")
        from dataclasses import replace

        super().__init__(replace(spec, arch="wan"), task=task, device=device, autocast_dtype=autocast_dtype,
                         noise_seeds=noise_seeds, text_dtype=text_dtype)
        self.spec = spec
        self.y_mode = spec.y_mode if y_mode is None else y_mode
        if self.y_mode not in WOW_Y_MODES:
            raise ValueError(f"unknown y_mode {self.y_mode!r}")
        self.in_channels = int(self.denoiser.config.in_channels)
        need = 16 + WOW_MASK_CHANNELS + 16
        if self.in_channels != need:
            raise ValueError(f"y_mode {self.y_mode!r} needs in_channels={need}, transformer has {self.in_channels}")
        self._pad_cache: dict[tuple[int, int], torch.Tensor] = {}
        self.pad_convergence: dict[str, float] = {}

    def pad_latent(self, h_lat: int, w_lat: int) -> torch.Tensor:
        """Official pending-frame padding latent ``[1,16,1,h,w]`` (y_mode ``mask0``, plan 7.1; cached per size).

        = latent frame ``(WOW_PAD_FRAMES - 1) // 4`` of the normalised causal-VAE encoding of an
        all-zero ([-1,1]) clip of ``WOW_PAD_FRAMES`` frames at ``(8h, 8w)``.
        """
        key = (int(h_lat), int(w_lat))
        if key not in self._pad_cache:
            clip = torch.zeros(1, 3, WOW_PAD_FRAMES, 8 * key[0], 8 * key[1], device=self.device)
            z = self.encode_video(clip)
            self._pad_cache[key] = z[:, :, -1:].contiguous()
            self.pad_convergence[f"{key[0]}x{key[1]}"] = float(
                (z[:, :, -1] - z[:, :, -2]).norm() / z[:, :, -1].norm())
            del z, clip
        return self._pad_cache[key]

    def condition_y(self, latents: torch.Tensor) -> torch.Tensor | None:
        pad = self.pad_latent(latents.shape[-2], latents.shape[-1])
        return build_condition_y(latents, self.y_mode, pad)

    @torch.no_grad()
    def features_from_latents(self, latents: torch.Tensor, timesteps: Sequence[int]) -> dict[str, torch.Tensor]:
        """As :meth:`WanFeatureExtractor.features_from_latents`, transformer input ``cat([x_sigma, y], 1)``."""
        y = self.condition_y(latents)
        if y is None:
            return super().features_from_latents(latents, timesteps)
        b = latents.shape[0]
        k = len(self.noise_seeds)
        eps = self.noise(tuple(latents.shape[1:]))
        y_k = y[:, None].expand(b, k, *y.shape[1:]).reshape(b * k, *y.shape[1:])
        result: dict[str, torch.Tensor] = {}
        for t in timesteps:
            if int(t) == 0:
                for pos, f in self._forward(torch.cat([latents, y], dim=1), 0).items():
                    result[layer_key(pos, 0)] = f
                continue
            x0 = latents[:, None].expand(b, k, *latents.shape[1:])
            x_t = self.add_noise(x0, eps[None].expand(b, k, *eps.shape[1:]), int(t))
            x_in = torch.cat([x_t.reshape(b * k, *latents.shape[1:]), y_k], dim=1).contiguous()
            feats = self._forward(x_in, int(t))
            for pos, f in feats.items():
                result[layer_key(pos, int(t))] = f.reshape(b, k, *f.shape[1:]).mean(1)
        return result

    def describe(self) -> dict[str, object]:
        d = super().describe()
        d.update({
            "name": self.spec.name,
            "arch": self.spec.arch,
            "repo_id": self.spec.repo_id,
            "source_file": self.spec.source_file,
            "transformer_in_channels": self.in_channels,
            "y_mode": self.y_mode,
            "y_definition": "Zero mask and padding latent from the unconditional clip",
            "clip_image_branch": "absent in WoW_video_dit.pt (no img_emb/k_img/v_img) -> CLIP unused",
            "pad_convergence_last_vs_prev_latent_frame_rel": dict(self.pad_convergence),
            "conversion": "official Wan key layout -> diffusers WanTransformer3DModel (wow_backbone.convert_wan_official_to_diffusers)",
        })
        return d


from mass_probe.features.wan_backbone import (
    WAN_VAE_TEMPORAL_STRIDE,
    WanVideoFeatureExtractor,
    wan_latent_num_frames,
)

WOW_VIDEO_Y_MODES = WOW_Y_MODES


def official_i2v_mask(batch: int, num_frames: int, h_lat: int, w_lat: int, first_frame_known: bool,
                      device=None, dtype=torch.float32) -> torch.Tensor:
    """Wan2.1 I2V condition mask ``[B, 4, F_lat, h, w]`` built exactly as the official code.

    diffusers ``pipeline_wan_i2v.py`` :468-478 (= WoW ``wan_video.py`` :210-223): a per-pixel-frame mask
    (1 = known frame, 0 = to be generated) of length ``num_frames``, frame 0 repeated
    ``vae_scale_factor_temporal = 4`` times, viewed as ``[B, F_lat, 4, h, w]`` and transposed to
    ``[B, 4, F_lat, h, w]``.  ``first_frame_known=False`` -> all zeros (plan 1.1 mask0).
    """
    m = torch.ones(batch, 1, num_frames, h_lat, w_lat, device=device, dtype=dtype)
    m[:, :, 1:] = 0
    if not first_frame_known:
        m[:, :, 0] = 0
    first = torch.repeat_interleave(m[:, :, 0:1], dim=2, repeats=WAN_VAE_TEMPORAL_STRIDE)
    m = torch.cat([first, m[:, :, 1:]], dim=2)
    m = m.view(batch, -1, WAN_VAE_TEMPORAL_STRIDE, h_lat, w_lat).transpose(1, 2)
    return m


class WowVideoFeatureExtractor(WowFeatureExtractor, WanVideoFeatureExtractor):
    """Extract clip features with a zero conditioning mask on every latent frame."""

    @torch.no_grad()
    def video_condition_y(self, video_m11: torch.Tensor, latents: torch.Tensor) -> torch.Tensor | None:
        """``y [B, 20, F, h, w]`` for a clip (see class docstring); ``latents`` = normalised clip latents."""
        b, c, f, h, w = latents.shape
        t = int(video_m11.shape[2])
        mask = official_i2v_mask(b, t, h, w, False, latents.device, latents.dtype)
        lat = self.pad_latent(h, w).to(latents).expand(b, c, f, h, w)
        if tuple(mask.shape) != (b, WOW_MASK_CHANNELS, f, h, w):
            raise ValueError(f"mask shape {tuple(mask.shape)} != {(b, WOW_MASK_CHANNELS, f, h, w)}")
        return torch.cat([mask, lat], dim=1)

    @torch.no_grad()
    def features_from_video_latents_y(self, latents: torch.Tensor, y: torch.Tensor | None,
                                      timesteps: Sequence[int]) -> dict[str, torch.Tensor]:
        """``{layer_key(pos, t): [B, 1536, F, h/2, w/2] fp32}``; transformer input ``cat([x_sigma, y], 1)``."""
        if y is None:
            return WanVideoFeatureExtractor.features_from_video_latents(self, latents, timesteps)
        b = latents.shape[0]
        k = len(self.noise_seeds)
        eps = self.noise_video(tuple(latents.shape[1:]))
        y_k = y[:, None].expand(b, k, *y.shape[1:]).reshape(b * k, *y.shape[1:])
        result: dict[str, torch.Tensor] = {}
        for t in timesteps:
            if int(t) == 0:
                for pos, f in self._forward_video(torch.cat([latents, y], dim=1), 0).items():
                    result[layer_key(pos, 0)] = f
                continue
            x0 = latents[:, None].expand(b, k, *latents.shape[1:])
            x_t = self.add_noise(x0, eps[None].expand(b, k, *eps.shape[1:]), int(t))
            x_in = torch.cat([x_t.reshape(b * k, *latents.shape[1:]), y_k], dim=1).contiguous()
            for pos, f in self._forward_video(x_in, int(t)).items():
                result[layer_key(pos, int(t))] = f.reshape(b, k, *f.shape[1:]).mean(1)
        return result

    @torch.no_grad()
    def features_from_video_latents(self, latents: torch.Tensor, timesteps: Sequence[int]) -> dict[str, torch.Tensor]:
        """Build the fixed conditioning channels for a latent video."""
        b, _c, f = latents.shape[:3]
        dummy = torch.zeros(b, 3, 1 + WAN_VAE_TEMPORAL_STRIDE * (f - 1), 1, 1, device=latents.device)
        return self.features_from_video_latents_y(latents, self.video_condition_y(dummy, latents), timesteps)

    @torch.no_grad()
    def extract_video(self, video_m11: torch.Tensor, timesteps: Sequence[int]) -> dict[str, torch.Tensor]:
        """``[B,3,T,H,W]`` in ``[-1,1]`` (``T = 1 + 4k``) -> ``{key: [B, 1536, F, H/16, W/16]}``."""
        wan_latent_num_frames(video_m11.shape[2])
        latents = self.encode_video(video_m11)
        y = self.video_condition_y(video_m11.to(self.device, torch.float32), latents)
        self.last_video_y = y
        return self.features_from_video_latents_y(latents, y, timesteps)

    def describe(self) -> dict[str, object]:
        d = WowFeatureExtractor.describe(self)
        d.update({
            "frames": ("clip of T = 1 + 4k frames -> causal Wan-VAE latent [16, 1+(T-1)//4, H/8, W/8] "
                       "(frame 0 alone, then blocks of 4); one DiT forward over all latent frames"),
            "tokens": "patch (1,2,2) -> (F, H/16, W/16) frame-major then row-major -> map [B, 1536, F, H/16, W/16]",
            "video_noise": ("frame-sequential: per seed one CPU generator, latent frames drawn in order as "
                            "randn((1,16,1,h,w)); frame 0 == single-frame noise; ALL latent frames noised "
                            "to the same sigma (official Wan2.1/WoW I2V: no clean first-frame latent in x)"),
            "video_y_definition": "Zero mask and fixed padding latent on every latent frame",
        })
        return d
