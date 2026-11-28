"""Load checks for the generative models and world models (paper appendix, visual model table).

Models: FLUX.1-schnell, MiniMax-H3, LTX-2.5 (22B, video branch), WoW-1-Wan-1.3B, Cosmos-Predict2.5-2B
(post-trained checkpoint, Text2World mode).

Every builder below mirrors the construction and weight loading of the original single-frame feature
extractors (the paper's object-property protocol) and runs ONE forward pass on a single synthetic
frame at the configured side length and one noise level (sigma = cfg["check_sigma"], noise seed 1000).
Hooked block outputs (video/image tokens only) are reported with common.tensor_stats.

Original code (paths relative to the project root):
  FLUX:    mass_probe/features/flux_backbone.py   (FluxFeatureExtractor)
  H3:      mass_probe_scripts/h3_ltx25/h3/h3_core.py             (H3Encoder)
  LTX:     mass_probe_scripts/h3_ltx25/ltx/ltx25_core.py         (LTXVideoCore)
  WoW:     mass_probe/features/wow_backbone.py    (WowFeatureExtractor, y_mode mask0)
  Cosmos:  mass_probe/features/cosmos_backbone.py (CosmosFeatureExtractor)
  wrappers (protocol v2_fair): mass_probe/v2_fair/models/{flux,minimax_h3,ltx25,wow,cosmos}.py

Key matching: diffusers/transformers ``from_pretrained(..., output_loading_info=True)`` reports
missing / unexpected / mismatched keys; native checkpoints (LTX-2.5 via ltx_core, Cosmos native
``net.*``) are loaded into meta-device modules with ``assign=True`` and compared key by key.
Keys deliberately not loaded by the original code are listed in cfg["allow_unexpected_substrings"].
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import common

NOISE_SEED = 1000


def _info_record(info, n_keys=None, allow_unexpected_substrings=()):
    """diffusers / transformers loading_info -> common.strict_load-style record."""
    info = info or {}
    missing = list(info.get("missing_keys", []) or [])
    unexpected = list(info.get("unexpected_keys", []) or [])
    mismatched = [str(x) for x in (info.get("mismatched_keys", []) or [])]
    errors = [str(x) for x in (info.get("error_msgs", []) or [])]
    unex_ok = [k for k in unexpected if any(s in k for s in allow_unexpected_substrings)]
    unex_bad = [k for k in unexpected if k not in unex_ok]
    return {
        "n_keys_in_checkpoint": n_keys,
        "missing_keys": missing,
        "unexpected_keys": unex_bad,
        "allowed_missing_keys": [],
        "allowed_unexpected_keys_count": len(unex_ok),
        "mismatched_keys": mismatched,
        "error_msgs": errors,
        "strict_match": not missing and not unex_bad and not mismatched and not errors,
    }


def _assign_load(module, sd, allow_unexpected_substrings=()):
    """load_state_dict(strict=False, assign=True) into a meta-device module, with a key report."""
    expected = set(module.state_dict().keys())
    got = set(sd.keys())
    missing = sorted(expected - got)
    unexpected = sorted(got - expected)
    module.load_state_dict(sd, strict=False, assign=True)
    left_meta = [n for n, p in list(module.named_parameters()) + list(module.named_buffers()) if p.is_meta]
    unex_ok = [k for k in unexpected if any(s in k for s in allow_unexpected_substrings)]
    unex_bad = [k for k in unexpected if k not in unex_ok]
    groups = {}
    for k in unex_ok:
        g = ".".join(p for p in k.split(".")[:3] if not p.isdigit())
        groups[g] = groups.get(g, 0) + 1
    return {
        "n_keys_in_checkpoint": len(sd),
        "n_keys_in_model": len(expected),
        "missing_keys": missing,
        "unexpected_keys": unex_bad,
        "allowed_missing_keys": [],
        "allowed_unexpected_keys_count": len(unex_ok),
        "allowed_unexpected_key_groups": dict(sorted(groups.items())[:40]),
        "params_left_on_meta": left_meta[:10],
        "strict_match": not missing and not unex_bad and not left_meta,
    }


def _merge(parts):
    """Combine per-component records (all must match)."""
    return {"components": parts, "strict_match": all(p.get("strict_match", False) for p in parts.values())}


def _dir(loc):
    p = common.resolve(loc)
    if p is None:
        raise FileNotFoundError("cannot resolve " + loc)
    return p


def _check_weights(cfg):
    """All weight locators of the config must resolve (files actually read by the loaders below)."""
    out = []
    for loc in cfg["weights"]:
        p = common.resolve(loc)
        out.append({"locator": loc, "found": p is not None, "bytes": (os.path.getsize(p) if p else None)})
    missing = [o["locator"] for o in out if not o["found"]]
    if missing:
        raise FileNotFoundError("unresolved weight locators: %s" % missing)
    return out


def _test_image(side, seed=0):
    """Deterministic synthetic RGB frame in [0, 1], [1, 3, side, side] (smooth gradient + noise)."""
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.linspace(0, 1, side), torch.linspace(0, 1, side), indexing="ij")
    base = torch.stack([xx, yy, 0.5 * (xx + yy)], 0)
    x = 0.8 * base + 0.2 * torch.rand((3, side, side), generator=g)
    return x.clamp(0, 1)[None]


def _randn(shape, seed=NOISE_SEED):
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn(tuple(shape), generator=g, dtype=torch.float32)


def _nparams(*mods):
    return int(sum(p.numel() for m in mods if m is not None for p in m.parameters()))


def load_flux_schnell(cfg, device):
    """= flux_backbone.FluxFeatureExtractor: VAE fp32, CLIP-L + T5-XXL bf16 empty prompt, transformer bf16."""
    from diffusers import AutoencoderKL, FluxTransformer2DModel
    from diffusers.pipelines.flux.pipeline_flux import FluxPipeline
    from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5TokenizerFast

    files = _check_weights(cfg)
    wd = _dir(cfg["repo_dir"])
    loads = {}
    vae, info = AutoencoderKL.from_pretrained(wd, subfolder="vae", torch_dtype=torch.float32, output_loading_info=True)
    vae = vae.to(device).eval().requires_grad_(False)
    loads["vae"] = _info_record(info)
    scale, shift = float(vae.config.scaling_factor), float(vae.config.shift_factor)

    tok = CLIPTokenizer.from_pretrained(wd, subfolder="tokenizer")
    te, info = CLIPTextModel.from_pretrained(wd, subfolder="text_encoder", torch_dtype=torch.bfloat16,
                                             output_loading_info=True)
    loads["text_encoder"] = _info_record(info)
    ids = tok([""], padding="max_length", max_length=tok.model_max_length, truncation=True, return_tensors="pt").input_ids
    with torch.no_grad():
        pooled = te.to(device).eval()(ids.to(device), output_hidden_states=False).pooler_output.to(torch.bfloat16)
    n_te = _nparams(te)
    del te
    tok2 = T5TokenizerFast.from_pretrained(wd, subfolder="tokenizer_2")
    te2, info = T5EncoderModel.from_pretrained(wd, subfolder="text_encoder_2", torch_dtype=torch.bfloat16,
                                               output_loading_info=True)
    loads["text_encoder_2"] = _info_record(info)
    ids2 = tok2([""], padding="max_length", max_length=cfg["t5_max_sequence_length"], truncation=True,
                return_tensors="pt").input_ids
    with torch.no_grad():
        seq = te2.to(device).eval()(ids2.to(device), output_hidden_states=False)[0].to(torch.bfloat16)
    n_te2 = _nparams(te2)
    del te2

    tr, info = FluxTransformer2DModel.from_pretrained(wd, subfolder="transformer", torch_dtype=torch.bfloat16,
                                                      output_loading_info=True)
    tr = tr.to(device).eval().requires_grad_(False)
    loads["transformer"] = _info_record(info)

    captured = {}
    hooks = []
    for pos in cfg["check_positions"]:
        attr = "transformer_blocks" if pos[0] == "D" else "single_transformer_blocks"
        blk = getattr(tr, attr)[int(pos[1:]) - 1]
        hooks.append(blk.register_forward_hook(
            lambda _m, _i, out, name=pos: captured.__setitem__(name, out[1])))

    side = int(cfg["input"]["side"])
    x = _test_image(side) * 2 - 1
    with torch.no_grad():
        z0 = (vae.encode(x.to(device)).latent_dist.mean - shift) * scale
        s = float(cfg["check_sigma"])
        xs = (1 - s) * z0 + s * _randn(z0.shape).to(device)
        n, c, h, w = xs.shape
        packed = FluxPipeline._pack_latents(xs, n, c, h, w)
        img_ids = FluxPipeline._prepare_latent_image_ids(1, h // 2, w // 2, device, torch.bfloat16)
        txt_ids = torch.zeros(seq.shape[1], 3, device=device, dtype=torch.bfloat16)
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
            tr(hidden_states=packed, encoder_hidden_states=seq, pooled_projections=pooled,
               timestep=torch.full((n,), s, device=device), img_ids=img_ids, txt_ids=txt_ids,
               guidance=None, return_dict=False)
    for hd in hooks:
        hd.remove()
    outs = {}
    for pos, t in captured.items():
        b, nt, d = t.shape
        outs[pos] = common.tensor_stats(t.float().reshape(b, h // 2, w // 2, d).permute(0, 3, 1, 2))
    return {"load": _merge(loads), "weights_found": files,
            "n_params": {"transformer": _nparams(tr), "vae": _nparams(vae), "clip_l": n_te, "t5_xxl": n_te2},
            "input": {"image": [1, 3, side, side], "latent": list(z0.shape), "sigma": s, "noise_seed": NOISE_SEED,
                      "text": "empty prompt: CLIP-L pooled [1,768] + T5-XXL [1,%d,4096]" % seq.shape[1]},
            "outputs": outs}


class _SkipEmptyRefiner(torch.nn.Module):
    """= h3_core._SkipEmptyRefiner: identity on an empty text stream (0 text rows), else the original refiner."""

    def __init__(self, orig):
        super().__init__()
        self.orig = orig

    def forward(self, hidden_states):
        if hidden_states.shape[1] == 0:
            return hidden_states
        return self.orig(hidden_states)


def load_minimax_h3(cfg, device):
    """= h3_core.H3Encoder (single frame T=1): diffusers MiniMaxH3Transformer3DModel bf16 + AutoencoderKLMiniMaxH3."""
    import json

    from diffusers import AutoencoderKLMiniMaxH3, MiniMaxH3Transformer3DModel
    from diffusers.modular_pipelines.minimax_h3.before_denoise import (MiniMaxH3PrepareLayoutStep,
                                                                      MiniMaxH3SetTimestepsStep)

    files = _check_weights(cfg)
    snap = common.resolve_hf_dir(cfg["hf_repo"], cfg["hf_revision"])
    if snap is None:
        raise FileNotFoundError("MiniMax-H3 snapshot not found")
    loads = {}
    tr, info = MiniMaxH3Transformer3DModel.from_pretrained(snap, subfolder="transformer", torch_dtype=torch.bfloat16,
                                                           output_loading_info=True)
    loads["transformer"] = _info_record(info)
    tr = tr.to(device).eval().requires_grad_(False)
    vae, info = AutoencoderKLMiniMaxH3.from_pretrained(snap, subfolder="vae", output_loading_info=True)
    loads["vae"] = _info_record(info)
    n_vae_total = _nparams(vae)
    vae.decoder = None
    vae = vae.to(device).eval().requires_grad_(False)
    vcfg = json.load(open(os.path.join(snap, "vae", "config.json")))
    lm = torch.tensor(vcfg["latents_mean"], dtype=torch.float32).view(1, -1, 1, 1, 1).to(device)
    ls = torch.tensor(vcfg["latents_std"], dtype=torch.float32).view(1, -1, 1, 1, 1).to(device)
    tr.token_refiner = _SkipEmptyRefiner(tr.token_refiner)
    text_dim = int(tr.config.text_dim)

    side = int(cfg["input"]["side"])
    x01 = _test_image(side)[:, :, None]
    pm = torch.tensor(cfg["pixel_mean"]).view(1, 3, 1, 1, 1)
    ps = torch.tensor(cfg["pixel_std"]).view(1, 3, 1, 1, 1)
    with torch.no_grad():
        lat = vae.encode(((x01 - pm) / ps).to(device)).latent_dist.mean
        z0 = ((lat.float() - lm) / ls).contiguous()
    s = float(cfg["check_sigma"])
    xs = (1 - s) * z0 + s * _randn(z0.shape).to(device)
    n, c, f, h, w = xs.shape
    t_aligned = 1
    n_a = int(round(t_aligned / cfg["fps"] * cfg["audio_latents_per_second"]))
    tags = torch.full((0,), 1, dtype=torch.long)
    pos_ids, ttags, vid, aud, txt, _ncv, _nca = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        tags, f, h, w, n_a, (1, 2, 2), 2, 2, 0, ())
    vs = int(vid[0])
    tv = 1.0 - s
    ts, tidx = MiniMaxH3SetTimestepsStep.build_row_timesteps(vid.cpu(), aud.cpu(), 0, 0, 0, tv, 0.0, tv, 1.0)
    rows = xs.reshape(n, c, f, 1, h // 2, 2, w // 2, 2).permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(
        n, f * (h // 2) * (w // 2), c * 4).contiguous()
    g = torch.Generator(device="cpu").manual_seed(int(cfg["audio_seed"]))
    arows = torch.randn((int(aud.numel()), 32), generator=g, dtype=torch.float32)[None].to(device)
    enc = torch.zeros((1, 0, text_dim), dtype=torch.float32, device=device)
    gh, gw = h // 2, w // 2
    captured = {}
    hooks = [tr.transformer_blocks[int(p[1:]) - 1].register_forward_hook(
        lambda _m, _i, out, name=p: captured.__setitem__(name, out[:, vs:])) for p in cfg["check_positions"]]
    with torch.no_grad():
        tr(hidden_states=rows, audio_hidden_states=arows, encoder_hidden_states=enc, timestep=ts.to(device),
           timestep_indices=tidx.to(device), token_tags=ttags.to(device), position_ids=pos_ids.to(device),
           video_indices=vid.to(device), audio_indices=aud.to(device), text_indices=txt.to(device), return_dict=False)
    for hd in hooks:
        hd.remove()
    outs = {k: common.tensor_stats(v.float().reshape(n, f, gh, gw, -1).permute(0, 4, 1, 2, 3)) for k, v in captured.items()}
    return {"load": _merge(loads), "weights_found": files,
            "n_params": {"transformer": _nparams(tr), "vae_total": n_vae_total, "vae_encoder_kept": _nparams(vae)},
            "input": {"image": [1, 3, 1, side, side], "latent": list(z0.shape), "sigma": s, "noise_seed": NOISE_SEED,
                      "network_timestep_video": tv, "audio_rows": int(aud.numel()), "text_rows": 0,
                      "packed_seq_len": int(pos_ids.shape[0])},
            "outputs": outs}


def load_ltx25_22b(cfg, device):
    """= ltx25_core.LTXVideoCore (build video_only): ltx_core builders, VAE encoder fp32, cached empty-prompt context."""
    from ltx_core.components.patchifiers import VideoLatentPatchifier
    from ltx_core.loader.registry import ModelRegistry
    from ltx_core.loader.single_gpu_model_builder import SingleGPUModelBuilder as Builder
    from ltx_core.loader.single_gpu_model_builder import _cast_floating_sd
    from ltx_core.model.transformer import LTXV_MODEL_COMFY_RENAMING_MAP, LTXVideoOnlyModelConfigurator
    from ltx_core.model.video_vae import VAE_ENCODER_COMFY_KEYS_FILTER, VideoEncoderConfigurator
    from ltx_core.tools import VideoLatentTools
    from ltx_core.types import SpatioTemporalScaleFactors, VideoLatentShape
    from ltx_pipelines.utils.helpers import modality_from_latent_state

    files = _check_weights(cfg)
    tr_path = common.resolve(cfg["transformer"])
    vae_path = common.resolve(cfg["vae"])
    ctx_path = common.resolve(cfg["empty_prompt_context"])
    dev = torch.device(device)
    reg = ModelRegistry(cache_models=False, cache_weights=False)
    allow = tuple(cfg["allow_unexpected_substrings"])

    b = Builder(model_class_configurator=LTXVideoOnlyModelConfigurator, model_path=tr_path,
                model_sd_ops=LTXV_MODEL_COMFY_RENAMING_MAP, registry=reg)
    model = b.meta_model(b.model_metadata(), b._module_ops)
    sd = _cast_floating_sd(b.load_sd([tr_path], reg, dev, LTXV_MODEL_COMFY_RENAMING_MAP).sd, torch.bfloat16)
    rec_tr = _assign_load(model, sd, allow)
    del sd
    model = model.to(dev).eval().requires_grad_(False)
    bv = Builder(model_class_configurator=VideoEncoderConfigurator, model_path=vae_path,
                 model_sd_ops=VAE_ENCODER_COMFY_KEYS_FILTER, registry=reg)
    vae = bv.meta_model(bv.model_metadata(), bv._module_ops)
    sdv = _cast_floating_sd(bv.load_sd([vae_path], reg, dev, VAE_ENCODER_COMFY_KEYS_FILTER).sd, torch.float32)
    rec_vae = _assign_load(vae, sdv)
    del sdv
    vae = vae.to(dev, torch.float32).eval().requires_grad_(False)
    ctx = torch.load(ctx_path, map_location="cpu", weights_only=False)
    context = ctx["video_context"].to(dev, torch.bfloat16)

    side = int(cfg["input"]["side"])
    x = (_test_image(side) - 0.5) / 0.5
    with torch.no_grad():
        z0 = vae(x[:, :, None].to(dev, torch.float32)).float()
    s = float(cfg["check_sigma"])
    xs = (1 - s) * z0 + s * _randn(z0.shape).to(dev)
    n, c, f, h, w = xs.shape
    sf = SpatioTemporalScaleFactors.default()
    tools = VideoLatentTools(VideoLatentPatchifier(patch_size=1), VideoLatentShape(n, c, f, h, w), float(cfg["rope_fps"]),
                             scale_factors=sf)
    state = tools.create_initial_state(dev, torch.bfloat16, initial_latent=xs.to(dev, torch.bfloat16).contiguous())
    video = modality_from_latent_state(state, context.expand(n, -1, -1).contiguous(),
                                       torch.full((n,), s, device=dev, dtype=torch.float32))
    captured = {}
    hooks = [model.transformer_blocks[int(p[1:]) - 1].register_forward_hook(
        lambda _m, _i, out, name=p: captured.__setitem__(name, out[0].x)) for p in cfg["check_positions"]]
    with torch.no_grad():
        model(video=video, audio=None, perturbations=None)
    for hd in hooks:
        hd.remove()
    outs = {k: common.tensor_stats(v.float().reshape(n, f, h, w, -1).permute(0, 4, 1, 2, 3)) for k, v in captured.items()}
    return {"load": _merge({"transformer_video_stream": rec_tr, "vae_encoder": rec_vae}), "weights_found": files,
            "n_params": {"transformer_video_stream": _nparams(model), "vae_encoder": _nparams(vae)},
            "input": {"image": [1, 3, 1, side, side], "latent": list(z0.shape), "sigma": s, "noise_seed": NOISE_SEED,
                      "context": list(context.shape), "audio": None},
            "outputs": outs}


def _wan_vae_and_prompt(cfg, device, loads):
    from diffusers import AutoencoderKLWan
    from diffusers.pipelines.wan.pipeline_wan import prompt_clean
    from transformers import AutoTokenizer, UMT5EncoderModel

    wan = _dir(cfg["wan_dir"])
    vae, info = AutoencoderKLWan.from_pretrained(wan, subfolder="vae", torch_dtype=torch.float32, output_loading_info=True)
    loads["vae"] = _info_record(info)
    vae = vae.to(device).eval().requires_grad_(False)
    out = {"vae": vae, "n_vae": _nparams(vae)}
    if cfg.get("text_encoder") == "umt5":
        tok = AutoTokenizer.from_pretrained(wan, subfolder="tokenizer")
        te, info = UMT5EncoderModel.from_pretrained(wan, subfolder="text_encoder", torch_dtype=torch.bfloat16,
                                                    output_loading_info=True)
        loads["text_encoder"] = _info_record(info)
        L = int(cfg["t5_max_sequence_length"])
        enc = tok([prompt_clean("")], padding="max_length", max_length=L, truncation=True, add_special_tokens=True,
                  return_attention_mask=True, return_tensors="pt")
        seq_len = int(enc.attention_mask.gt(0).sum(dim=1)[0])
        with torch.no_grad():
            hs = te.to(device).eval()(enc.input_ids.to(device), enc.attention_mask.to(device)).last_hidden_state
        cond = torch.zeros(1, L, hs.shape[-1], dtype=torch.bfloat16, device=device)
        cond[0, :seq_len] = hs[0, :seq_len].to(torch.bfloat16)
        out["cond"] = cond
        out["n_te"] = _nparams(te)
        out["prompt_tokens"] = seq_len
        del te
    return out


def _wan_encode(vae, video_m11):
    c = vae.config.z_dim
    m = torch.tensor(vae.config.latents_mean, dtype=torch.float32).view(1, c, 1, 1, 1)
    sd = torch.tensor(vae.config.latents_std, dtype=torch.float32).view(1, c, 1, 1, 1)
    z = vae.encode(video_m11.to(torch.float32)).latent_dist.mean
    return (z - m.to(z.device)) / sd.to(z.device)


def _hook_blocks(blocks, positions, store):
    return [blocks[int(p[1:]) - 1].register_forward_hook(
        lambda _m, _i, out, name=p: store.__setitem__(name, out)) for p in positions]


def load_wow_1p3b(cfg, device):
    """= wow_backbone.WowFeatureExtractor(y_mode='mask0'): converted diffusers WanTransformer3DModel (in_channels 36)."""
    from diffusers import WanTransformer3DModel

    files = _check_weights(cfg)
    loads = {}
    wan = _wan_vae_and_prompt(cfg, device, loads)
    vae = wan["vae"]
    conv = _dir(cfg["converted_dir"])
    tr, info = WanTransformer3DModel.from_pretrained(conv, subfolder="transformer", torch_dtype=torch.bfloat16,
                                                     output_loading_info=True)
    loads["transformer_converted"] = _info_record(info)
    tr = tr.to(device).eval().requires_grad_(False)
    side = int(cfg["input"]["side"])
    x = (_test_image(side) - 0.5) / 0.5
    with torch.no_grad():
        z0 = _wan_encode(vae, x[:, :, None].to(device))
        pad_frames = int(cfg["pad_frames"])
        zp = _wan_encode(vae, torch.zeros(1, 3, pad_frames, side, side, device=device))[:, :, -1:]
    y = torch.cat([torch.zeros(1, 4, 1, z0.shape[-2], z0.shape[-1], device=device), zp], 1)
    s = float(cfg["check_sigma"])
    xs = (1 - s) * z0 + s * _randn(z0.shape).to(device)
    captured = {}
    hooks = _hook_blocks(tr.blocks, cfg["check_positions"], captured)
    with torch.no_grad(), torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
        tr(hidden_states=torch.cat([xs, y], 1).to(torch.bfloat16), timestep=torch.full((1,), 1000.0 * s, device=device),
           encoder_hidden_states=wan["cond"], return_dict=False)
    for hd in hooks:
        hd.remove()
    gh, gw = z0.shape[-2] // 2, z0.shape[-1] // 2
    outs = {k: common.tensor_stats(v.float().reshape(1, 1, gh, gw, -1)[:, 0].permute(0, 3, 1, 2)) for k, v in captured.items()}
    return {"load": _merge(loads), "weights_found": files,
            "n_params": {"transformer": _nparams(tr), "vae": wan["n_vae"], "umt5": wan["n_te"]},
            "input": {"image": [1, 3, 1, side, side], "latent": list(z0.shape), "y": list(y.shape), "sigma": s,
                      "noise_seed": NOISE_SEED, "timestep": 1000.0 * s, "empty_prompt_tokens": wan["prompt_tokens"],
                      "padding_latent_source_frames": pad_frames},
            "outputs": outs}


def load_cosmos25_2b(cfg, device):
    """= cosmos_backbone.CosmosFeatureExtractor: native imaginaire ckpt renamed in memory -> CosmosTransformer3DModel."""
    from accelerate import init_empty_weights
    from diffusers import CosmosTransformer3DModel

    files = _check_weights(cfg)
    loads = {}
    wan = _wan_vae_and_prompt(cfg, device, loads)
    vae = wan["vae"]
    native = torch.load(common.resolve(cfg["checkpoint"]), map_location="cpu", weights_only=True, mmap=True)
    rename = cfg["rename_native_to_diffusers"]
    drop = tuple(cfg["drop_substrings"])
    dit, dropped = {}, []
    for key, value in native.items():
        k = key[len("net."):] if key.startswith("net.") else key
        if any(sub in k for sub in drop):
            dropped.append(key)
            continue
        for old, rep in rename:
            k = k.replace(old, rep)
        if k in dit:
            raise KeyError("rename collision: %s" % key)
        dit[k] = value
    tcfg = dict(cfg["transformer_config"])
    for kk in ("max_size", "patch_size", "rope_scale"):
        tcfg[kk] = tuple(tcfg[kk])
    with init_empty_weights():
        tr = CosmosTransformer3DModel(**tcfg)
    rec = _assign_load(tr, dit)
    rec["dropped_native_keys"] = len(dropped)
    loads["transformer"] = rec
    tr = tr.to(device, dtype=torch.bfloat16).eval().requires_grad_(False)
    emb = torch.load(common.resolve(cfg["text_embedding"]), map_location="cpu", weights_only=True)
    if emb.dim() == 2:
        emb = emb[None]
    cond = emb.to(device, torch.bfloat16)
    side = int(cfg["input"]["side"])
    x = (_test_image(side) - 0.5) / 0.5
    with torch.no_grad():
        z0 = _wan_encode(vae, x[:, :, None].to(device))
    s = float(cfg["check_sigma"])
    xs = (1 - s) * z0 + s * _randn(z0.shape).to(device)
    n, _, f, h, w = xs.shape
    captured = {}
    hooks = _hook_blocks(tr.transformer_blocks, cfg["check_positions"], captured)
    with torch.no_grad(), torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16):
        tr(hidden_states=xs.to(torch.bfloat16), timestep=torch.full((n,), s, device=device, dtype=torch.float32),
           encoder_hidden_states=cond.expand(n, -1, -1),
           condition_mask=torch.zeros(n, 1, f, h, w, device=device, dtype=torch.bfloat16),
           padding_mask=torch.zeros(1, 1, h, w, device=device, dtype=torch.bfloat16), return_dict=False)
    for hd in hooks:
        hd.remove()
    gh, gw = h // 2, w // 2
    outs = {k: common.tensor_stats(v.float().reshape(n, f, gh, gw, -1)[:, 0].permute(0, 3, 1, 2)) for k, v in captured.items()}
    return {"load": _merge(loads), "weights_found": files,
            "n_params": {"transformer": _nparams(tr), "vae": wan["n_vae"]},
            "input": {"image": [1, 3, 1, side, side], "latent": list(z0.shape), "sigma": s, "noise_seed": NOISE_SEED,
                      "timestep": s, "text_embedding": list(cond.shape), "mode": "Text2World (condition/padding mask 0)"},
            "outputs": outs}


MODELS = {
    "flux_schnell": load_flux_schnell,
    "minimax_h3": load_minimax_h3,
    "ltx25_22b": load_ltx25_22b,
    "wow_1p3b": load_wow_1p3b,
    "cosmos25_2b": load_cosmos25_2b,
}
