"""Frozen NVIDIA Cosmos-Predict2.5-2B (video world-model DiT) single-frame adapter.

Plan: ``$ROOT/diffusion_encoder/plans/world_model_plan_v1.0.txt`` section 1.2 (the pipeline).
Baseline protocol (must be identical): ``plans/video_plan_v1.0.txt`` /
:mod:`mass_probe.features.wan_backbone` (``wan21_1p3b``): same Wan2.1 VAE, latent
normalisation, single frame T = 1, flow-matching sigma grid, K = 4 CPU-generator seeds,
bf16 DiT + bf16 autocast, fp32 VAE, hooks on block outputs.  Public API identical to
:class:`~mass_probe.features.wan_backbone.WanFeatureExtractor`.

Weights (modelscope ``nv-community/Cosmos-Predict2.5-2B``, NVIDIA Open Model License;
``env_setup/weights_manifest_cosmos.json``): native imaginaire checkpoints (``net.*`` keys,
bf16), one per row:

* ``cosmos25_2b``        base/post-trained/81edfebe-..._ema_bf16.pt   (official default "2B/post-trained")
* ``cosmos25_2b_pre``    base/pre-trained/d20b7120-..._ema_bf16.pt     (official default "2B/pre-trained"; plan 7.2)
* ``cosmos25_2b_pre_act`` base/pre-trained/308eb96c-.../model_ema_bf16.pt (init of robot/action-cond; plan 7.2)
* ``cosmos25_2b_act``    robot/action-cond/38c6c645-..._ema_bf16.pt   (+ 2 action-embedder MLPs)
* ``cosmos25_2b_policy`` robot/policy/libero/model.pt                 (Cosmos-Policy, same DiT)

Code path (plan 1.2 option (a)): diffusers 0.40 ``CosmosTransformer3DModel`` with the
"Cosmos-2.5-Predict-Base-2B" config and the key renaming of the official diffusers
conversion script ``scripts/convert_cosmos_to_diffusers.py`` (v0.40.0; copied to
``logs/wm1/cos/upstream/``), applied in memory (:func:`convert_native_state_dict`), then
``load_state_dict(strict=True)``: missing = unexpected = 0 for every row.  Keys dropped
exactly as the convert script does are non-parameter bookkeeping only (training counters,
RoPE ``pos_embedder.{seq,dim_*_range}`` buffers that diffusers recomputes, Transformer-Engine
``_extra_state``).  The action-cond row's ``action_embedder_B_D / _B_3D`` MLPs are loaded
strictly into :class:`ActionChunkEmbedder` (native
``ActionChunkConditionedMinimalV1LVGDiT``); see "null action" below.

Representation (file:line evidence in the execution log / plans/wm_S0_cosmos.md)
------------------------------------------------------------------------------
``image in [-1, 1]`` -> video ``[B,3,1,H,W]`` -> Wan2.1 VAE (``tokenizer.pth`` is byte-identical
to Wan2.1_VAE.pth; the local diffusers ``AutoencoderKLWan`` of Wan2.1-T2V-1.3B-Diffusers is
reused, fp32) posterior mean -> ``(z - latents_mean) / latents_std`` (same 16-d constants as the
native ``Wan2pt1VAEInterface``; ``load_mean_std=False`` -> no extra image normalisation) ->
``x_sigma = (1 - sigma) x0 + sigma eps`` (native ``RectifiedFlow.get_interpolation``) -> **one**
transformer forward in Text2World mode (no conditioning frame: condition-mask channel = 0,
padding-mask channel = 0, ``fps=None``) with **timestep input = sigma** (native: discrete
timestep ``1000 sigma`` times ``net.timestep_scale = 0.001``; the EDM-trained pre-trained ckpt
uses ``RectifiedFlowScaling`` ``c_noise = t = sigma``; diffusers pipeline passes ``sigma``),
**no shift** (``shift=5`` only shapes the training/sampling distribution of sigma) and the
empty-prompt Cosmos-Reason1 embedding ``cr1_empty_string_text_embeddings.pt``
``[1, 512, 100352]`` (projected inside the DiT by ``crossattn_proj`` 100352 -> 1024), no CFG.

Store keys ``<pos>_t<t>`` with ``sigma = t / 1000``: mass ``t in {0,150,255,420,671}``,
material ``{150,255,420}``; ``t > 0`` averages K = 4 fixed noise draws, ``t = 0`` is one
noiseless forward (identical to wan_backbone).

Layer positions (1-based): ``L4 / L7 / L14 / L21 / L28`` = output of
``transformer_blocks[d - 1]`` (``[B, T*gh*gw, 2048]``, before ``norm_out``).  Token order:
``CosmosPatchEmbed`` reshapes ``[B,C,T,H,W]`` to ``(T, H/2, W/2)`` row-major then
``flatten(1, 3)`` -> frame-major, row-major, same as Wan -> ``wan_tokens_to_map``.

Null action (``cosmos25_2b_act``): the native ``ActionChunkConditionedMinimalV1LVGDiT.forward``
embeds the actions of latent frames 1..T-1 and prepends a hard-coded **zero** embedding for
latent frame 0 (``torch.zeros_like(action_emb[:, :1])``); the sum is added to the timestep
embedding and the AdaLN-LoRA input.  With a single latent frame (T = 1) the action embedding is
exactly zero for every action input, so the forward equals the base DiT forward with the
action-cond weights.  ``cosmos25_2b_policy``: Cosmos-Policy writes actions / proprio / value as
latent frames of the same DiT (no extra heads); only the single image frame is fed.

``diffusers`` is imported lazily (pure helpers are unit-tested without it).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from mass_probe.features.diffusion_backbone import NOISE_SEEDS, layer_key, parse_layer_key, psnr, to_m11
from mass_probe.features.wan_backbone import (
    WAN_MASS_TIMESTEPS,
    WAN_MATERIAL_TIMESTEPS,
    denormalize_latents,
    flow_add_noise,
    normalize_latents,
    wan_tokens_to_map,
)
from mass_probe.paths import MS_MODELS_DIR as _MS_DIR
from mass_probe.paths import PROJECT_ROOT

__all__ = [
    "COSMOS_BLOCK_DEPTHS",
    "COSMOS_MASS_TIMESTEPS",
    "COSMOS_MATERIAL_TIMESTEPS",
    "COSMOS_POSITIONS",
    "COSMOS_SPECS",
    "COSMOS_TRANSFORMER_CONFIG",
    "ActionChunkEmbedder",
    "CosmosFeatureExtractor",
    "CosmosModelSpec",
    "convert_native_state_dict",
    "cosmos_position_target",
    "cosmos_sigma",
    "cosmos_timestep",
    "flow_add_noise",
    "layer_key",
    "parse_layer_key",
    "psnr",
    "to_m11",
]

COSMOS_BLOCK_DEPTHS: tuple[int, ...] = (4, 7, 14, 21, 28)
COSMOS_POSITIONS: tuple[str, ...] = tuple(f"L{d}" for d in COSMOS_BLOCK_DEPTHS)
COSMOS_MASS_TIMESTEPS: tuple[int, ...] = WAN_MASS_TIMESTEPS
COSMOS_MATERIAL_TIMESTEPS: tuple[int, ...] = WAN_MATERIAL_TIMESTEPS
COSMOS_PIXEL_STRIDE: int = 16
COSMOS_PATCH_SIZE: tuple[int, int, int] = (1, 2, 2)
FORWARD_PROCESS = ("flow_matching sigma=t/1000, x=(1-sigma)x0+sigma*eps, no shift; "
                   "timestep input = sigma (native 1000*sigma x timestep_scale 0.001)")

COSMOS_TRANSFORMER_CONFIG: dict[str, object] = {
    "in_channels": 16 + 1,
    "out_channels": 16,
    "num_attention_heads": 16,
    "attention_head_dim": 128,
    "num_layers": 28,
    "mlp_ratio": 4.0,
    "text_embed_dim": 1024,
    "adaln_lora_dim": 256,
    "max_size": (128, 240, 240),
    "patch_size": (1, 2, 2),
    "rope_scale": (1.0, 3.0, 3.0),
    "concat_padding_mask": True,
    "extra_pos_embed_type": None,
    "use_crossattn_projection": True,
    "crossattn_proj_in_channels": 100352,
    "encoder_hidden_states_channels": 1024,
}

_RENAME_2_0: dict[str, str] = {
    "t_embedder.1": "time_embed.t_embedder",
    "t_embedding_norm": "time_embed.norm",
    "blocks": "transformer_blocks",
    "adaln_modulation_self_attn.1": "norm1.linear_1",
    "adaln_modulation_self_attn.2": "norm1.linear_2",
    "adaln_modulation_cross_attn.1": "norm2.linear_1",
    "adaln_modulation_cross_attn.2": "norm2.linear_2",
    "adaln_modulation_mlp.1": "norm3.linear_1",
    "adaln_modulation_mlp.2": "norm3.linear_2",
    "self_attn": "attn1",
    "cross_attn": "attn2",
    "q_proj": "to_q",
    "k_proj": "to_k",
    "v_proj": "to_v",
    "output_proj": "to_out.0",
    "q_norm": "norm_q",
    "k_norm": "norm_k",
    "mlp.layer1": "ff.net.0.proj",
    "mlp.layer2": "ff.net.2",
    "x_embedder.proj.1": "patch_embed.proj",
    "final_layer.adaln_modulation.1": "norm_out.linear_1",
    "final_layer.adaln_modulation.2": "norm_out.linear_2",
    "final_layer.linear": "proj_out",
}
_DROP_SUBSTRINGS: tuple[str, ...] = (
    "accum_video_sample_counter",
    "accum_image_sample_counter",
    "accum_iteration",
    "accum_train_in_hours",
    "pos_embedder.seq",
    "pos_embedder.dim_spatial_range",
    "pos_embedder.dim_temporal_range",
    "_extra_state",
)
_ACTION_PREFIXES: tuple[str, ...] = ("action_embedder_B_D.", "action_embedder_B_3D.")

_COSMOS_DIR = str(PROJECT_ROOT / "cache" / "modelscope" / "nv-community" / "Cosmos-Predict2.5-2B")
_WAN13 = f"{_MS_DIR}/Wan-AI--Wan2.1-T2V-1.3B-Diffusers/snapshots/master"
CR1_EMPTY_EMBEDDING = "robot/action-cond/cr1_empty_string_text_embeddings.pt"


@dataclass(frozen=True)
class CosmosModelSpec:
    """Static description of one Cosmos-Predict2.5-2B row (same attributes as ``WanModelSpec``)."""

    name: str
    display: str
    arch: str
    repo_id: str
    weights_dir: str
    weights_dir_material: str
    ckpt: str
    variant: str
    approx_params_m: float
    mass_image_size: int = 256
    vae_dir: str = _WAN13
    text_embedding: str = CR1_EMPTY_EMBEDDING
    fp16_variant: bool = False
    hidden_dim: int = 2048

    @property
    def positions(self) -> tuple[str, ...]:
        return COSMOS_POSITIONS

    @property
    def family(self) -> str:
        return "diffusion"


_REPO = "nv-community/Cosmos-Predict2.5-2B (modelscope mirror of nvidia/Cosmos-Predict2.5-2B; NVIDIA Open Model License)"
COSMOS_SPECS: dict[str, CosmosModelSpec] = {
    "cosmos25_2b": CosmosModelSpec(
        "cosmos25_2b", "cosmos25_2b", "cosmos", _REPO, _COSMOS_DIR, _COSMOS_DIR,
        "base/post-trained/81edfebe-bd6a-4039-8c1d-737df1a790bf_ema_bf16.pt", "base", 2059.2),
    "cosmos25_2b_pre": CosmosModelSpec(
        "cosmos25_2b_pre", "cosmos25_2b_pre", "cosmos", _REPO, _COSMOS_DIR, _COSMOS_DIR,
        "base/pre-trained/d20b7120-df3e-4911-919d-db6e08bad31c_ema_bf16.pt", "base", 2059.2),
    "cosmos25_2b_pre_act": CosmosModelSpec(
        "cosmos25_2b_pre_act", "cosmos25_2b_pre_act", "cosmos", _REPO, _COSMOS_DIR, _COSMOS_DIR,
        "base/pre-trained/308eb96c-c4c0-4a06-9cc1-103a43beff28/model_ema_bf16.pt", "base", 2059.2),
    "cosmos25_2b_act": CosmosModelSpec(
        "cosmos25_2b_act", "cosmos25_2b_act", "cosmos", _REPO, _COSMOS_DIR, _COSMOS_DIR,
        "robot/action-cond/38c6c645-7d41-4560-8eeb-6f4ddc0e6574_ema_bf16.pt", "action_cond", 2059.2),
    "cosmos25_2b_policy": CosmosModelSpec(
        "cosmos25_2b_policy", "cosmos25_2b_policy", "cosmos", _REPO, _COSMOS_DIR, _COSMOS_DIR,
        "robot/policy/libero/model.pt", "policy", 2059.2),
}


def cosmos_sigma(t: int) -> float:
    """Flow-matching noise level of the store key ``t``: ``sigma = t / 1000`` (same grid as Wan)."""
    return float(int(t)) / 1000.0


def cosmos_timestep(t: int) -> float:
    """Transformer ``timestep`` input for key ``t``: ``sigma`` itself (native ``1000 sigma * 0.001``)."""
    return cosmos_sigma(t)


def cosmos_position_target(position: str) -> int:
    """``"L4"`` -> ``3`` (index into ``CosmosTransformer3DModel.transformer_blocks``)."""
    if position not in COSMOS_POSITIONS:
        raise ValueError(f"unknown Cosmos position {position!r}")
    return int(position[1:]) - 1


def convert_native_state_dict(native: dict[str, torch.Tensor]) -> tuple[
        dict[str, torch.Tensor], dict[str, torch.Tensor], list[str], dict[str, str]]:
    """Native ``net.*`` checkpoint -> diffusers ``CosmosTransformer3DModel`` keys (convert script semantics).

    Returns ``(dit_state, action_state, dropped_keys, old_to_new)``: ``action_state`` holds the
    ``action_embedder_B_D / _B_3D`` tensors (prefix ``net.`` removed, kept un-renamed) and
    ``dropped_keys`` the native keys removed by the convert script's special-key handlers.
    Raises on a rename collision (convert script asserts the same).
    """
    dit: dict[str, torch.Tensor] = {}
    action: dict[str, torch.Tensor] = {}
    dropped: list[str] = []
    old2new: dict[str, str] = {}
    for key, value in native.items():
        k = key.removeprefix("net.")
        if k.startswith(_ACTION_PREFIXES):
            action[k] = value
            continue
        if any(s in k for s in _DROP_SUBSTRINGS):
            dropped.append(key)
            continue
        new = k
        for old, rep in _RENAME_2_0.items():
            new = new.replace(old, rep)
        if new in dit:
            raise KeyError(f"rename collision: {key} -> {new}")
        dit[new] = value
        old2new[key] = new
    return dit, action, sorted(dropped), old2new


class _Mlp(nn.Module):
    """= native ``Mlp`` (action_conditioned_minimal_v1_lvg_dit.py): fc1 -> GELU(tanh) -> fc2 (drop 0)."""

    def __init__(self, d_in: int, d_hidden: int, d_out: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.activation = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(d_hidden, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.activation(self.fc1(x)))


class ActionChunkEmbedder(nn.Module):
    """Action embedders of the native ``ActionChunkConditionedMinimalV1LVGDiT`` (bridge 256x320 row).

    ``action_dim = 7``, 4 actions per latent frame (``temporal_compression_ratio``) -> input 28,
    hidden ``4 * 2048``, outputs 2048 (added to the timestep embedding) and 3 x 2048 (added to the
    AdaLN-LoRA input).  :meth:`frame_embeddings` reproduces the native forward: per-latent-frame
    embeddings for frames 1..T-1 and a hard-coded zero row for latent frame 0.
    """

    def __init__(self, action_dim: int = 7, per_latent_frame: int = 4, model_channels: int = 2048) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.per_latent_frame = per_latent_frame
        d_in = action_dim * per_latent_frame
        self.action_embedder_B_D = _Mlp(d_in, model_channels * 4, model_channels)
        self.action_embedder_B_3D = _Mlp(d_in, model_channels * 4, model_channels * 3)

    def frame_embeddings(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``action [B, n_actions, action_dim]`` (``n_actions = 4 (T-1)``) -> ``([B,T,D], [B,T,3D])``.

        Native: ``rearrange(action, "b t d -> b 1 (t d)")`` -> ``"b 1 (t d) -> b t d"`` with
        ``t = n_actions // 4``; MLPs; ``cat([zeros_like(emb[:, :1]), emb], 1)``.
        """
        b, n, d = action.shape
        a = action.reshape(b, n // self.per_latent_frame, self.per_latent_frame * d)
        e_d = self.action_embedder_B_D(a)
        e_3d = self.action_embedder_B_3D(a)
        z_d = torch.zeros(b, 1, e_d.shape[-1], dtype=e_d.dtype, device=e_d.device)
        z_3d = torch.zeros(b, 1, e_3d.shape[-1], dtype=e_3d.dtype, device=e_3d.device)
        return torch.cat([z_d, e_d], 1), torch.cat([z_3d, e_3d], 1)


class CosmosFeatureExtractor:
    """Single frame -> Wan2.1 VAE -> flow noise to ``sigma = t/1000`` -> one Cosmos DiT forward -> hooked blocks.

    Args:
        spec: ``COSMOS_SPECS[...]``.
        task: ``"mass"`` or ``"material"`` (same weights; recorded only).
        device: torch device string.
        autocast_dtype: transformer autocast dtype (plan: bf16; weights are bf16).
        noise_seeds: the K fixed seeds (plan: 1000..1003).
    """

    def __init__(
        self,
        spec: CosmosModelSpec,
        task: str = "mass",
        device: str = "cuda:0",
        autocast_dtype: torch.dtype | None = torch.bfloat16,
        noise_seeds: Sequence[int] = NOISE_SEEDS,
    ) -> None:
        from diffusers import AutoencoderKLWan

        if task not in ("mass", "material"):
            raise ValueError(f"task must be 'mass' or 'material', got {task!r}")
        if spec.arch != "cosmos":
            raise ValueError(f"CosmosFeatureExtractor needs arch 'cosmos', got {spec.arch!r}")
        self.spec = spec
        self.task = task
        self.device = torch.device(device)
        self.autocast_dtype = autocast_dtype
        self.noise_seeds = tuple(int(s) for s in noise_seeds)
        self.weights_dir = Path(spec.weights_dir if task == "mass" else spec.weights_dir_material)
        self.weight_dtype = torch.bfloat16

        vae = AutoencoderKLWan.from_pretrained(spec.vae_dir, subfolder="vae", torch_dtype=torch.float32)
        self.vae = vae.to(self.device, dtype=torch.float32).eval().requires_grad_(False)
        self.latents_mean = [float(v) for v in self.vae.config.latents_mean]
        self.latents_std = [float(v) for v in self.vae.config.latents_std]
        self.latent_channels = int(self.vae.config.z_dim)

        emb = torch.load(self.weights_dir / spec.text_embedding, map_location="cpu", weights_only=True)
        if emb.dim() == 2:
            emb = emb[None]
        self.cond_seq = emb.to(self.device, self.weight_dtype)

        self.denoiser, self.action_embedder, self.load_report = self._load_transformer()
        cfg = self.denoiser.config
        self.hidden_dim = int(cfg.num_attention_heads * cfg.attention_head_dim)
        if tuple(cfg.patch_size) != COSMOS_PATCH_SIZE:
            raise ValueError(f"unexpected patch size {cfg.patch_size}")
        if self.cond_seq.shape[-1] != int(cfg.crossattn_proj_in_channels):
            raise ValueError(f"text embedding width {self.cond_seq.shape[-1]} != crossattn_proj_in_channels "
                             f"{cfg.crossattn_proj_in_channels}")

        self._captured: dict[str, torch.Tensor] = {}
        self._hooks: list = []
        for pos in COSMOS_POSITIONS:
            block = self.denoiser.transformer_blocks[cosmos_position_target(pos)]
            self._hooks.append(block.register_forward_hook(self._make_hook(pos)))
        self.num_parameters = int(sum(p.numel() for p in self.denoiser.parameters()))
        self._noise_cache: dict[tuple[int, ...], torch.Tensor] = {}

    def _load_transformer(self):
        from accelerate import init_empty_weights
        from diffusers import CosmosTransformer3DModel

        path = self.weights_dir / self.spec.ckpt
        native = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        dit_sd, action_sd, dropped, old2new = convert_native_state_dict(native)
        with init_empty_weights():
            tr = CosmosTransformer3DModel(**COSMOS_TRANSFORMER_CONFIG)
        expected = set(tr.state_dict().keys())
        missing = sorted(expected - set(dit_sd))
        unexpected = sorted(set(dit_sd) - expected)
        res = tr.load_state_dict(dit_sd, strict=True, assign=True)
        meta_left = [n for n, p in list(tr.named_parameters()) + list(tr.named_buffers()) if p.is_meta]
        if meta_left:
            raise RuntimeError(f"parameters left on meta device: {meta_left[:5]}")
        tr = tr.to(self.device, dtype=self.weight_dtype).eval().requires_grad_(False)
        act = None
        act_res = None
        if action_sd:
            act = ActionChunkEmbedder()
            act_res = act.load_state_dict(action_sd, strict=True)
            act = act.to(self.device, dtype=self.weight_dtype).eval().requires_grad_(False)
        elif self.spec.variant == "action_cond":
            raise RuntimeError("action-cond checkpoint without action_embedder keys")
        report = {
            "ckpt": str(path),
            "n_native_keys": len(native),
            "n_dit_keys_loaded": len(dit_sd),
            "n_model_state_keys": len(expected),
            "missing_keys": missing,
            "unexpected_keys": unexpected,
            "strict_load_result": {"missing_keys": list(res.missing_keys), "unexpected_keys": list(res.unexpected_keys)},
            "dropped_non_parameter_keys": dropped,
            "n_dropped": len(dropped),
            "action_embedder_keys": sorted(action_sd),
            "action_embedder_strict_load": (None if act_res is None else
                                            {"missing_keys": list(act_res.missing_keys),
                                             "unexpected_keys": list(act_res.unexpected_keys)}),
            "dit_dtypes": sorted({str(v.dtype) for v in dit_sd.values()}),
            "n_renamed": sum(1 for k, v in old2new.items() if k.removeprefix("net.") != v),
        }
        del native
        return tr, act, report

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
            "variant": self.spec.variant,
            "repo_id": self.spec.repo_id,
            "weights_dir": str(self.weights_dir),
            "ckpt": self.spec.ckpt,
            "denoiser_class": type(self.denoiser).__name__,
            "code_path": "diffusers 0.40 CosmosTransformer3DModel + convert_cosmos_to_diffusers.py (v0.40.0) key mapping, strict load",
            "num_parameters": self.num_parameters,
            "num_layers": int(cfg.num_layers),
            "hidden_dim": self.hidden_dim,
            "patch_size": list(cfg.patch_size),
            "transformer_config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in COSMOS_TRANSFORMER_CONFIG.items()},
            "weight_dtype": str(self.weight_dtype),
            "vae": f"AutoencoderKLWan (diffusers) from {self.spec.vae_dir}/vae, fp32 (== native tokenizer.pth Wan2.1 VAE)",
            "vae_latents_mean": self.latents_mean,
            "vae_latents_std": self.latents_std,
            "latent_channels": self.latent_channels,
            "forward_process": FORWARD_PROCESS,
            "timestep_input": "sigma in [0,1] (no x1000; no shift)",
            "noise_seeds": list(self.noise_seeds),
            "conditioning": ("empty prompt: cr1_empty_string_text_embeddings.pt [1,512,100352] (Cosmos-Reason1 full-concat, "
                             "per-layer normalised), crossattn_proj inside the DiT; no CFG; condition-mask channel 0 "
                             "(Text2World, no conditioning frame); padding-mask channel 0; fps None"),
            "action": ("action_cond: frame-0 action embedding is the native hard-coded zero pad -> no contribution at T=1"
                       if self.spec.variant == "action_cond" else "none"),
            "frames": "single frame T=1 -> 1 latent frame (causal Wan VAE)",
            "latent": "(Wan VAE posterior mean - latents_mean) / latents_std per channel (fp32 encode)",
            "tokens": "patch (1,2,2) -> (H/16, W/16) row-major (CosmosPatchEmbed reshape + flatten(1,3), frame-major)",
            "hook": "transformer_blocks[d-1] output (before norm_out)",
            "autocast_dtype": str(self.autocast_dtype),
            "positions": list(self.positions),
            "pixel_stride": COSMOS_PIXEL_STRIDE,
            "load_report": {k: v for k, v in self.load_report.items() if k != "dropped_non_parameter_keys"},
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
        """``[K, *latent_shape]`` fixed noise (CPU generator, seed 1000+k), cached per shape (= Wan)."""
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
    def velocity(self, x_in: torch.Tensor, timestep_value: float, cond: torch.Tensor | None = None) -> torch.Tensor:
        """Raw DiT output (velocity ``v = eps - x0``) for ``[n,16,F,h,w]`` at an explicit ``timestep`` value.

        Text2World inputs: condition mask 0, padding mask 0 (pipeline_cosmos2_5_predict.py conventions).
        Hooks fire as a side effect (``self._captured``).
        """
        n, _, f, h, w = x_in.shape
        x = x_in.to(self.device, self.weight_dtype)
        timestep = torch.full((n,), float(timestep_value), device=self.device, dtype=torch.float32)
        cond_mask = torch.zeros(n, 1, f, h, w, device=self.device, dtype=self.weight_dtype)
        pad_mask = torch.zeros(1, 1, h, w, device=self.device, dtype=self.weight_dtype)
        ctx_seq = (self.cond_seq if cond is None else cond.to(self.device, self.weight_dtype)).expand(n, -1, -1)
        ac = (torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype)
              if self.autocast_dtype is not None else torch.autocast(device_type=self.device.type, enabled=False))
        with ac:
            out = self.denoiser(hidden_states=x, timestep=timestep, encoder_hidden_states=ctx_seq,
                                condition_mask=cond_mask, padding_mask=pad_mask, return_dict=False)[0]
        return out.float()

    @torch.no_grad()
    def forward_tokens(self, x_in: torch.Tensor, t: int) -> dict[str, torch.Tensor]:
        """One transformer forward on ``[n,16,F,h,w]`` at key ``t``; returns raw hooked tokens ``{pos: [n, N, 2048]}``."""
        self._captured.clear()
        self.velocity(x_in, cosmos_timestep(t))
        out = {name: self._captured[name] for name in self.positions}
        self._captured.clear()
        return out

    @torch.no_grad()
    def _forward(self, x_in: torch.Tensor, t: int) -> dict[str, torch.Tensor]:
        _, _, f, h_lat, w_lat = x_in.shape
        if h_lat % 2 or w_lat % 2:
            raise ValueError(f"latent {h_lat}x{w_lat} not divisible by 2 (Cosmos patch (1,2,2))")
        gh, gw = h_lat // 2, w_lat // 2
        toks = self.forward_tokens(x_in, t)
        return {name: wan_tokens_to_map(v.to(torch.float32), f, gh, gw, frame=0) for name, v in toks.items()}

    @torch.no_grad()
    def features_from_latents(self, latents: torch.Tensor, timesteps: Sequence[int]) -> dict[str, torch.Tensor]:
        """``{layer_key(pos, t): [B, 2048, h/2, w/2] fp32}`` (K-seed average for t>0); latents ``[B,16,1,h,w]``."""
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
        """Channel dim per position (all = transformer inner dim 2048)."""
        return {p: self.hidden_dim for p in self.positions}

    def close(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


from mass_probe.features.wan_backbone import (
    frame_sequential_noise,
    wan_latent_num_frames,
    wan_tokens_to_video_map,
)

COSMOS_NATIVE_VIDEO_NOTE = ("native base-2B training: 720p, 16 fps, state_t=24 latent frames (93 video frames), "
                            "0/1/2 conditional latent frames w.p. .5/.25/.25, RoPE without fps modulation "
                            "(temporal position = integer latent-frame index), rope_scale (t,h,w) = (1,3,3)")


class CosmosVideoFeatureExtractor(CosmosFeatureExtractor):
    """Multi-frame (``T = 1 + 4k``, e.g. 17) Cosmos-Predict2.5-2B variant: one DiT forward over the whole clip.

    ``[B,3,T,H,W]`` -> causal Wan2.1 VAE (identical weights to ``wan21_1p3b``) ``[B,16,F,h,w]``
    (``F = 1 + (T-1)//4``; 17 -> 5) -> flow noise to ``sigma = t/1000`` on **all** latent frames
    (Text2World: no conditioning frame; condition-mask channel 0 on every frame) with the
    frame-sequential K = 4 seeds of :func:`wan_backbone.frame_sequential_noise` (latent frame 0
    shares the single-frame noise) -> **one** transformer forward over ``F * h/2 * w/2`` tokens
    (full non-causal 3D self-attention; 3D RoPE with ``fps=None`` -> temporal position = integer
    latent-frame index 0..F-1, as the native ``rope_enable_fps_modulation=False``) at
    ``timestep = sigma`` (a ``[n]`` timestep, broadcast to every frame; the diffusers pipeline's
    ``[n,1,F,1,1]`` per-frame timestep with all frames equal is the same computation) ->
    hooked ``transformer_blocks[d-1]`` outputs reshaped frame-major to ``[B, 2048, F, h/2, w/2]``.
    Single-frame methods are inherited unchanged (``extract`` / ``features_from_latents`` = T = 1).
    """

    def noise_video(self, latent_shape: tuple[int, ...]) -> torch.Tensor:
        """``[K, 16, F, h, w]`` frame-sequential fixed noise (= ``WanVideoFeatureExtractor.noise_video``), cached."""
        c, f, h, w = (int(v) for v in latent_shape)
        key = ("video", c, f, h, w)
        if key not in self._noise_cache:
            self._noise_cache[key] = frame_sequential_noise(self.noise_seeds, c, f, h, w).to(self.device)
        return self._noise_cache[key]

    @torch.no_grad()
    def _forward_video(self, x_in: torch.Tensor, t: int) -> dict[str, torch.Tensor]:
        _, _, f, h_lat, w_lat = x_in.shape
        if h_lat % 2 or w_lat % 2:
            raise ValueError(f"latent {h_lat}x{w_lat} not divisible by 2 (Cosmos patch (1,2,2))")
        gh, gw = h_lat // 2, w_lat // 2
        toks = self.forward_tokens(x_in, t)
        return {name: wan_tokens_to_video_map(v.to(torch.float32), f, gh, gw) for name, v in toks.items()}

    @torch.no_grad()
    def features_from_video_latents(self, latents: torch.Tensor, timesteps: Sequence[int]) -> dict[str, torch.Tensor]:
        """``{layer_key(pos, t): [B, 2048, F, h/2, w/2] fp32}`` (K-seed average for t > 0); latents ``[B,16,F,h,w]``."""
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
        """``[B,3,T,H,W]`` in ``[-1,1]`` (``T = 1 + 4k``) -> ``{key: [B, 2048, F, H/16, W/16]}``."""
        wan_latent_num_frames(video_m11.shape[2])
        return self.features_from_video_latents(self.encode_video(video_m11), timesteps)

    def describe(self) -> dict[str, object]:
        d = super().describe()
        d.update({
            "frames": ("clip of T = 1 + 4k frames -> causal Wan2.1 VAE latent [16, 1+(T-1)//4, H/8, W/8] "
                       "(frame 0 alone, then blocks of 4); one DiT forward over all latent frames "
                       "(Text2World: all latent frames noised, condition mask 0)"),
            "tokens": "patch (1,2,2) -> (F, H/16, W/16) frame-major then row-major -> map [B, 2048, F, H/16, W/16]",
            "video_noise": ("frame-sequential: per seed one CPU generator, latent frames drawn in order as "
                            "randn((1,16,1,h,w)); frame 0 == single-frame noise (= wan21_1p3b)"),
            "rope": ("diffusers CosmosRotaryPosEmbed with fps=None: temporal position = latent-frame index "
                     "0..F-1 (native rope_enable_fps_modulation=False); rope_scale (1,3,3)"),
            "timestep_layout": "[n] (same sigma for every latent frame)",
            "native_video_note": COSMOS_NATIVE_VIDEO_NOTE,
        })
        return d
