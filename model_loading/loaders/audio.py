"""Audio encoders (RealImpact material / distance analyses): load checks.

Each function rebuilds the encoder exactly as the original feature-extraction scripts do,
loads the pinned weights with explicit key matching, runs one forward pass on a single
synthetic 2-second 16 kHz impact-like waveform with the model's own frontend, and returns
statistics of the pooled features (mean / onset pooling) for the paper layers.

Original feature-extraction scripts (paths relative to the project root):
  BEATs / random BEATs : release_audio_encoders/work/audio_encoder/src/ri_extract.py + src/common.py
  AudioMAE             : release_audio_encoders/work/audio_encoder/src/ri_extract_audiomae.py
  AST                  : release_audio_encoders/work/audio_encoder/src/ri_extract_ast.py
  Whisper-large-v3     : release_audio_encoders/work/audio_encoder/src/ri_extract_whisper.py
  Qwen2.5-Omni audio   : release_audio_encoders/work/audio_encoder/src/ri_extract_qwenomni.py

Environment: MODEL_ROOT, HF_HUB_CACHE_DIRS (see common.py); optional BEATS_CODE_DIR pointing to the
official BEATs source directory (BEATs.py, backbone.py, modules.py from microsoft/unilm/beats).
"""
import os
import sys

import numpy as np

import common

SR = 16000
N_SAMPLES = 32000


def _setup_torch():
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch


def _test_waveform(peak=0.95, seed=0):
    """Deterministic 2 s impact-like signal: decaying partials + small noise, peak-normalized to 0.95
    (the paper's peak-normalized condition)."""
    rng = np.random.RandomState(seed)
    t = np.arange(N_SAMPLES, dtype=np.float64) / SR
    x = np.zeros_like(t)
    for f, tau, a in ((523.0, 0.35, 1.0), (1371.0, 0.15, 0.6), (2890.0, 0.06, 0.4), (4410.0, 0.03, 0.3)):
        x += a * np.exp(-t / tau) * np.sin(2 * np.pi * f * t)
    x += 0.01 * rng.randn(N_SAMPLES) * np.exp(-t / 0.5)
    x[:160] = 0.0
    x = x * (peak / np.abs(x).max())
    return x.astype(np.float32)


def _n_params(m):
    return int(sum(p.numel() for p in m.parameters()))


def _pool_stats(name_fmt, per_layer, layers):
    """per_layer: dict layer -> (mean_vec [B,D], onset_vec [B,D])."""
    out = {}
    for L in layers:
        mv, ov = per_layer[L]
        out[name_fmt % (L, "mean")] = common.tensor_stats(mv)
        out[name_fmt % (L, "onset")] = common.tensor_stats(ov)
    return out


def _input_desc(cfg, extra=None):
    d = dict(cfg["input"])
    d["waveform"] = "synthetic decaying partials + noise, seed 0, peak 0.95, 2 s at 16 kHz"
    if extra:
        d.update(extra)
    return d


def _resolve_dir(loc):
    p = common.resolve(loc, download=False)
    if p is None:
        raise FileNotFoundError("cannot resolve %s" % loc)
    return p


def _safetensors_state_dict(path, prefix_keep=None, strip=None, to_float=True):
    from safetensors import safe_open
    sd = {}
    with safe_open(path, framework="pt") as f:
        for k in f.keys():
            if prefix_keep is not None and not k.startswith(prefix_keep):
                continue
            t = f.get_tensor(k)
            if to_float and t.is_floating_point():
                t = t.float()
            kk = k[len(strip):] if (strip and k.startswith(strip)) else k
            sd[kk] = t
    return sd


def _beats_common(cfg, device):
    """Follows src/common.py load_beats + beats_all_layers (ri_extract.py)."""
    torch = _setup_torch()
    sys.dont_write_bytecode = True
    code_dir = os.environ.get("BEATS_CODE_DIR") or _resolve_dir(cfg["code_dir"])
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    from BEATs import BEATs, BEATsConfig
    ckpt_path = common.resolve(cfg["weights"][0], download=False)
    if ckpt_path is None:
        raise FileNotFoundError(cfg["weights"][0])
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    bcfg = BEATsConfig(ckpt["cfg"])
    if cfg.get("random_init", False):
        torch.manual_seed(int(cfg.get("seed", 0)))
        model = BEATs(bcfg)
        sd_model = model.state_dict()
        load = {
            "n_keys_in_checkpoint": 0,
            "missing_keys": [], "unexpected_keys": [],
            "allowed_missing_keys": [], "allowed_unexpected_keys": [],
            "strict_match": True,
            "random_init": True, "seed": int(cfg.get("seed", 0)),
            "note": "no weights loaded by design; checkpoint used only for its architecture cfg",
            "n_model_keys": len(sd_model),
            "param_checksum_sum_abs": float(sum(float(v.double().abs().sum()) for v in sd_model.values() if v.is_floating_point())),
        }
        res = model.load_state_dict(ckpt["model"], strict=False)
        load["structure_matches_pretrained_keys"] = (len(res.missing_keys) == 0 and len(res.unexpected_keys) == 0)
        torch.manual_seed(int(cfg.get("seed", 0)))
        model = BEATs(bcfg)
        load["rebuild_checksum_equal"] = abs(float(sum(float(v.double().abs().sum()) for v in model.state_dict().values() if v.is_floating_point())) - load["param_checksum_sum_abs"]) == 0.0
    else:
        model = BEATs(bcfg)
        load = common.strict_load(model, ckpt["model"])
    model.eval().to(device)

    wav = torch.from_numpy(_test_waveform()).unsqueeze(0).to(device)
    pad = torch.zeros_like(wav, dtype=torch.bool)
    with torch.no_grad():
        fbank = model.preprocess(wav)
        padding_mask = model.forward_padding_mask(fbank, pad)
        fbank = fbank.unsqueeze(1)
        features = model.patch_embedding(fbank)
        features = features.reshape(features.shape[0], features.shape[1], -1).transpose(1, 2)
        features = model.layer_norm(features)
        padding_mask = model.forward_padding_mask(features, padding_mask)
        if model.post_extract_proj is not None:
            features = model.post_extract_proj(features)
        x = model.dropout_input(features)
        n_layers = len(model.encoder.layers)
        _, layer_results = model.encoder(x, padding_mask=padding_mask, layer=n_layers - 1)
        outs = [lr[0].transpose(0, 1).contiguous() for lr in layer_results]
        ref, _ = model.extract_features(wav, padding_mask=pad)
    assert len(outs) == 13, len(outs)
    T = outs[0].shape[1]
    assert T == 96, T
    per = {}
    for L in cfg["layers"]:
        h = outs[L]
        per[L] = (h.mean(1), h[:, :24].mean(1))
    rec = {
        "load": load,
        "n_params": _n_params(model),
        "input": _input_desc(cfg, {"fbank_frames": int(fbank.shape[2]), "n_tokens": int(T)}),
        "outputs": _pool_stats("layer%d_%s", per, cfg["layers"]),
        "checks": {"last_layer_equals_extract_features_maxabs": float((outs[-1] - ref).abs().max())},
    }
    return rec


def load_beats(cfg, device):
    return _beats_common(cfg, device)


def load_beats_random(cfg, device):
    return _beats_common(cfg, device)


def load_audiomae(cfg, device):
    """Follows ri_extract_audiomae.py: load_model / fbank_to_input / all_layers / pool_indices."""
    import json
    torch = _setup_torch()
    import timm
    from torchaudio.compliance import kaldi
    snap = common.resolve_hf_dir(cfg["hf_repo"], cfg["revision"], download=False)
    if snap is None:
        raise FileNotFoundError(cfg["hf_repo"])
    with open(os.path.join(snap, "config.json")) as f:
        hcfg = json.load(f)
    pcfg = dict(hcfg["pretrained_cfg"])
    pcfg["hf_hub_id"] = cfg["hf_repo"]
    pcfg["source"] = "hf-hub"
    if "num_classes" in hcfg:
        pcfg["num_classes"] = hcfg["num_classes"]
    model = timm.create_model(hcfg["architecture"], pretrained=False, pretrained_cfg=pcfg, **hcfg.get("model_args", {}))
    wpath = common.resolve(cfg["weights"][0], download=False)
    sd = _safetensors_state_dict(wpath, to_float=False)
    from timm.models.vision_transformer import checkpoint_filter_fn
    sd = checkpoint_filter_fn(sd, model)
    load = common.strict_load(model, sd)
    model = model.eval().to(device)
    assert list(model.patch_embed.grid_size) == [64, 8], model.patch_embed.grid_size
    assert int(model.num_prefix_tokens) == 1 and len(model.blocks) == 12

    wav = torch.from_numpy(_test_waveform()).unsqueeze(0)
    fb = kaldi.fbank(wav, htk_compat=True, sample_frequency=SR, use_energy=False, window_type="hanning",
                     num_mel_bins=128, dither=0.0, frame_shift=10)
    n_frames = fb.shape[0]
    fb = torch.nn.functional.pad(fb, (0, 0, 0, 1024 - n_frames))
    x = ((fb - (-4.2677393)) / (4.5689974 * 2)).view(1, 1, 1024, 128).to(device)
    with torch.no_grad():
        h = model.patch_embed(x)
        h = model._pos_embed(h)
        h = model.patch_drop(h)
        h = model.norm_pre(h)
        outs = [h]
        for blk in model.blocks:
            h = blk(h)
            outs.append(h)
        ff = model.forward_features(x)
    npt = model.num_prefix_tokens
    outs = [o[:, npt:] for o in outs]
    n_valid_tp = sum(1 for p in range(64) if 16 * p + 15 <= n_frames - 1)
    tok_time = torch.arange(64 * 8, device=x.device) // 8
    mean_idx = torch.nonzero(tok_time < n_valid_tp).squeeze(1)
    onset_idx = torch.nonzero(tok_time < 3).squeeze(1)
    per = {L: (outs[L][:, mean_idx].mean(1), outs[L][:, onset_idx].mean(1)) for L in cfg["layers"]}
    return {
        "load": load,
        "n_params": _n_params(model),
        "input": _input_desc(cfg, {"fbank_frames": int(n_frames), "n_mean_tokens": int(mean_idx.numel()),
                                   "n_onset_tokens": int(onset_idx.numel())}),
        "outputs": _pool_stats("layer%d_%s", per, cfg["layers"]),
        "checks": {"norm_of_manual_block12_vs_forward_features_maxabs":
                   float((model.norm(outs[12]) - ff[:, npt:]).abs().max())},
    }


def load_ast(cfg, device):
    """Follows ri_extract_ast.py: ASTModel.from_pretrained + ASTFeatureExtractor + hidden_states pooling."""
    torch = _setup_torch()
    from transformers import ASTConfig, ASTFeatureExtractor, ASTModel
    snap = common.resolve_hf_dir(cfg["hf_repo"], cfg["revision"], download=False)
    if snap is None:
        raise FileNotFoundError(cfg["hf_repo"])
    acfg = ASTConfig.from_pretrained(snap)
    acfg._attn_implementation = cfg.get("attn_implementation", "sdpa")
    model = ASTModel(acfg)
    sd = _safetensors_state_dict(common.resolve(cfg["weights"][0], download=False),
                                 strip="audio_spectrogram_transformer.")
    load = common.strict_load(model, sd, allow_unexpected=tuple(cfg.get("allow_unexpected", ())))
    model = model.eval().to(device)
    fe = ASTFeatureExtractor.from_pretrained(snap)
    iv = fe([_test_waveform()], sampling_rate=SR, return_tensors="pt")["input_values"]
    padv = float((fe.padding_value - fe.mean) / (fe.std * 2)) if fe.do_normalize else float(fe.padding_value)
    is_pad = (iv[0] == padv).all(-1)
    n_frames = int(is_pad.int().argmax()) if bool(is_pad.any()) else iv.shape[1]
    n_t, n_f = 101, 12
    tok_t = torch.arange(n_f * n_t) % n_t
    n_valid_t = (n_frames - 1 - 15) // 10 + 1
    valid = torch.nonzero(tok_t < n_valid_t).flatten()
    onset = torch.nonzero(tok_t <= 3).flatten()
    with torch.no_grad():
        hs = model(iv.to(device), output_hidden_states=True).hidden_states
    assert len(hs) == 13
    per = {}
    for L in cfg["layers"]:
        h = hs[L][:, 2:, :]
        per[L] = (h[:, valid].mean(1), h[:, onset].mean(1))
    return {
        "load": load,
        "n_params": _n_params(model),
        "input": _input_desc(cfg, {"input_values_shape": list(iv.shape), "real_frames": n_frames,
                                   "n_mean_tokens": int(valid.numel()), "n_onset_tokens": int(onset.numel()),
                                   "attn_implementation": getattr(model.config, "_attn_implementation", None)}),
        "outputs": _pool_stats("layer%d_%s", per, cfg["layers"]),
    }


def load_whisper(cfg, device):
    """Follows ri_extract_whisper.py: WhisperModel(fp32).encoder, default WhisperFeatureExtractor (30 s padding),
    hooks on encoder layers (layer 32 taken before encoder.layer_norm)."""
    torch = _setup_torch()
    from transformers import WhisperConfig, WhisperFeatureExtractor, WhisperModel
    snap = common.resolve_hf_dir(cfg["hf_repo"], cfg["revision"], download=False)
    if snap is None:
        raise FileNotFoundError(cfg["hf_repo"])
    wcfg = WhisperConfig.from_pretrained(snap)
    wcfg._attn_implementation = cfg.get("attn_implementation", "sdpa")
    model = WhisperModel(wcfg)
    sd = _safetensors_state_dict(common.resolve(cfg["weights"][0], download=False), strip="model.", to_float=False)
    load = common.strict_load(model, sd)
    enc = model.encoder
    del model.decoder
    enc = enc.float().to(device).eval()
    fe = WhisperFeatureExtractor.from_pretrained(snap)
    x = fe([_test_waveform()], sampling_rate=SR, return_tensors="pt")["input_features"].to(device)
    buf = {}
    layers = list(cfg["layers"])

    def mk(k):
        def f(mod, args, out):
            buf[k] = (out[0] if isinstance(out, tuple) else out).detach()
        return f
    handles = [enc.layers[k - 1].register_forward_hook(mk(k)) for k in layers]
    with torch.no_grad():
        o = enc(x, output_hidden_states=True)
    for h in handles:
        h.remove()
    hs = o.hidden_states
    per = {k: (buf[k][:, :100].mean(1), buf[k][:, :25].mean(1)) for k in layers}
    checks = {"hook_vs_hidden_states_layer8_maxabs": float((buf[8] - hs[8]).abs().max()) if 8 in buf else None,
              "layer32_pre_ln_vs_hidden_states32_post_ln_maxabs": float((enc.layer_norm(buf[32]) - hs[32]).abs().max()) if 32 in buf else None}
    return {
        "load": load,
        "n_params": _n_params(enc),
        "n_params_note": "encoder only (decoder loaded for strict key check, then discarded)",
        "input": _input_desc(cfg, {"input_features_shape": list(x.shape), "encoder_tokens": int(hs[0].shape[1]),
                                   "attn_implementation": getattr(enc.config, "_attn_implementation", None)}),
        "outputs": _pool_stats("layer%d_%s", per, layers),
        "checks": checks,
    }


def load_qwen_omni_audio(cfg, device):
    """Follows ri_extract_qwenomni.py: load_encoder / fe_official / select_frames / encode_batch / LayerTap."""
    torch = _setup_torch()
    from transformers import AutoConfig, WhisperFeatureExtractor
    from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniAudioEncoder
    snap = common.resolve_hf_dir(cfg["hf_repo"], cfg["revision"], download=False)
    if snap is None:
        raise FileNotFoundError(cfg["hf_repo"])
    acfg = AutoConfig.from_pretrained(snap).thinker_config.audio_config
    acfg._attn_implementation = cfg.get("attn_implementation", "sdpa")
    torch.manual_seed(0)
    enc = Qwen2_5OmniAudioEncoder(acfg)
    prefix = cfg["key_prefix"]
    sd = _safetensors_state_dict(common.resolve(cfg["weights"][0], download=False), prefix_keep=prefix, strip=prefix)
    load = common.strict_load(enc, sd)
    enc = enc.float().to(device).eval()
    fe = WhisperFeatureExtractor.from_pretrained(snap)
    out = fe([_test_waveform()], sampling_rate=SR, padding="max_length", return_attention_mask=True,
             return_tensors="pt", max_length=int(cfg["fe_max_length"]))
    feat, mask = out["input_features"], out["attention_mask"]
    lens = mask.sum(-1)
    flat = feat.permute(0, 2, 1)[mask.bool()].permute(1, 0)
    aft = (lens - 1) // 2 + 1
    layers = list(cfg["layers"])
    buf = {}

    def mk(k):
        def f(mod, inp, o):
            buf[k] = (o[0] if isinstance(o, (tuple, list)) else o).detach()
        return f
    handles = [enc.layers[k - 1].register_forward_hook(mk(k)) for k in layers]
    with torch.no_grad():
        enc(flat.to(device), feature_lens=lens.to(device), aftercnn_lens=aft.to(device))
    for h in handles:
        h.remove()
    n_tok = int(aft[0])
    per = {}
    for k in layers:
        h = buf[k].view(1, n_tok, -1)
        per[k] = (h.mean(1), h[:, :25].mean(1))
    return {
        "load": load,
        "n_params": _n_params(enc),
        "input": _input_desc(cfg, {"encoder_input_frames": int(lens[0]), "encoder_tokens": n_tok,
                                   "fe_padded_frames": int(feat.shape[-1]),
                                   "attn_implementation": getattr(enc.config, "_attn_implementation", None)}),
        "outputs": _pool_stats("layer%d_%s", per, layers),
    }


MODELS = {
    "beats_iter3_plus_as2m": load_beats,
    "beats_random_init": load_beats_random,
    "audiomae_vitb16_as2m": load_audiomae,
    "ast_audioset_10_10_0_4593": load_ast,
    "whisper_large_v3_encoder": load_whisper,
    "qwen2_5_omni_7b_audio_encoder": load_qwen_omni_audio,
}
