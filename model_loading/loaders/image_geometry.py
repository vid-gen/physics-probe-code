"""Load checks for the image foundation models and the geometry / segmentation models.

Covered backbones (configs/image_geometry.json):
  DINOv3 ViT-S/16, ViT-B/16, ViT-L/16, ViT-H+/16, ViT-7B/16   (transformers DINOv3ViTModel)
  MAE ViT-L/16                                                 (transformers ViTMAEModel)
  SigLIP 2 Base (512)                                          (transformers SiglipVisionModel)
  SAM3 vision backbone                                         (transformers Sam3VisionModel, vision tensors only)
  MoGe-2 ViT-L                                                 (microsoft/MoGe MoGeModel)
  VGGT-1B aggregator                                           (facebookresearch/vggt Aggregator)
  Video Depth Anything-B (feature hooks and native depth head) (DepthAnything/Video-Depth-Anything)

Every builder follows the feature-extraction code that produced the paper features (the source file is named in
each function and in the config field `feature_code`). All analyses (single-image object properties, Genesis
videos, IntPhys2, layer-wise and model-size analyses) build the image / geometry / segmentation backbones through
the same per-model adapters, so a single loading path per model is checked here.

Third-party code is not shipped. Point these environment variables to checkouts at the commits given in the
config (`third_party_code`):
  VGGT_REPO   facebookresearch/vggt checkout
  MOGE_REPO   microsoft/MoGe checkout;  MOGE_PYLIB: directory with utils3d==0.1.3 and einops==0.8.2 (optional)
  VDA_REPO    DepthAnything/Video-Depth-Anything checkout;  VDA_PYLIB: directory with einops==0.4.1 and easydict
Run the Video Depth Anything check in its own process (`--models video_depth_anything_vitb`), because it pins a
different einops version than MoGe.
"""
import copy
import glob
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import common



def _weights(cfg):
    paths = []
    for loc in cfg["weights"]:
        p = common.resolve(loc)
        if p is None:
            raise FileNotFoundError("cannot resolve weight locator %s" % loc)
        paths.append(p)
    return paths


def _weight_record(cfg, paths):
    return [{"locator": loc, "bytes": os.path.getsize(path)}
            for loc, path in zip(cfg["weights"], paths)]


def _n_params(module):
    return int(sum(p.numel() for p in module.parameters()))


def _hf_loading_info(info, n_ckpt, allow_missing=(), allow_unexpected=()):
    """Turn transformers' output_loading_info into the same record as common.strict_load."""
    missing = list(info.get("missing_keys", []))
    unexpected = list(info.get("unexpected_keys", []))
    mismatched = [str(x) for x in info.get("mismatched_keys", [])]

    def split(keys, prefixes):
        ok = [k for k in keys if any(k.startswith(p) for p in prefixes)]
        return ok, [k for k in keys if k not in ok]

    miss_ok, miss_bad = split(missing, allow_missing)
    unex_ok, unex_bad = split(unexpected, allow_unexpected)
    return {
        "n_keys_in_checkpoint": n_ckpt,
        "missing_keys": miss_bad,
        "unexpected_keys": unex_bad,
        "mismatched_keys": mismatched,
        "allowed_missing_keys": miss_ok,
        "allowed_unexpected_keys": unex_ok,
        "strict_match": len(miss_bad) == 0 and len(unex_bad) == 0 and len(mismatched) == 0,
        "method": "transformers from_pretrained(output_loading_info=True)",
    }


def _count_keys(paths):
    n = 0
    for p in paths:
        if p.endswith(".safetensors"):
            from safetensors import safe_open
            with safe_open(p, framework="pt", device="cpu") as fh:
                n += len(list(fh.keys()))
        elif p.endswith((".bin", ".pt", ".pth")):
            n += len(torch.load(p, map_location="cpu", weights_only=True))
    return n


def _find_module(model, dotted_suffix):
    """Find a submodule by name suffix (some transformers versions wrap the tower in .vision_model)."""
    for name, mod in model.named_modules():
        if name == dotted_suffix or name.endswith("." + dotted_suffix):
            return mod
    raise AttributeError("%s has no submodule *%s" % (type(model).__name__, dotted_suffix))


def _autocast(device, dtype_name):
    if dtype_name is None:
        return torch.autocast(device_type=torch.device(device).type, enabled=False)
    return torch.autocast(device_type=torch.device(device).type, dtype=getattr(torch, dtype_name))


def _rand_image(side, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(1, 3, side, side, generator=g)


def _add_path(env, required=True):
    p = os.environ.get(env)
    if not p:
        if required:
            raise RuntimeError("set %s (see module docstring)" % env)
        return
    if p not in sys.path:
        sys.path.insert(0, p)



def load_dinov3(cfg, device):
    from transformers import AutoModel

    paths = _weights(cfg)
    wdir = os.path.dirname(paths[0])
    model, info = AutoModel.from_pretrained(wdir, dtype=torch.float32, local_files_only=True,
                                            output_loading_info=True)
    model.eval().requires_grad_(False).to(device)
    load = _hf_loading_info(info, _count_keys(paths))
    n_layers = int(model.config.num_hidden_layers)
    n_reg = int(getattr(model.config, "num_register_tokens", 0))
    assert n_layers == cfg["num_layers"], (n_layers, cfg["num_layers"])
    assert n_reg == 4
    side = cfg["input"]["check_side"]
    mean = torch.tensor(cfg["preprocessing"]["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(cfg["preprocessing"]["std"]).view(1, 3, 1, 1)
    x = ((_rand_image(side) - mean) / std).to(device)
    with torch.inference_mode(), _autocast(device, cfg["autocast_dtype"]):
        res = model(pixel_values=x, output_hidden_states=True)
        hs = res.hidden_states
        assert len(hs) == n_layers + 1
        outs = {}
        for l in cfg["check_layers"]:
            t = model.norm(hs[l]).float()
            patch = t[:, 1 + n_reg:]
            g = side // 16
            outs["L%02d_patch_tokens" % l] = common.tensor_stats(patch.reshape(1, g, g, -1))
            outs["L%02d_cls" % l] = common.tensor_stats(t[:, 0])
        last_ok = float((model.norm(hs[-1]).float() - res.last_hidden_state.float()).abs().max())
    return {"load": load, "n_params": _n_params(model), "weights": _weight_record(cfg, paths),
            "input": {"shape": list(x.shape), "desc": "random RGB, ImageNet-normalized, %dx%d" % (side, side)},
            "outputs": outs, "checks": {"norm_last_hidden_vs_last_hidden_state_max_abs": last_ok,
                                         "num_register_tokens": n_reg}}



def load_mae(cfg, device):
    from transformers import ViTMAEModel

    paths = _weights(cfg)
    wdir = os.path.dirname(paths[0])
    model, info = ViTMAEModel.from_pretrained(wdir, local_files_only=True, dtype=torch.float32,
                                              output_loading_info=True)
    model.config.mask_ratio = 0.0
    if hasattr(model, "embeddings"):
        model.embeddings.config.mask_ratio = 0.0
    model.eval().requires_grad_(False).to(device)
    load = _hf_loading_info(info, _count_keys(paths), allow_unexpected=tuple(cfg["allow_unexpected_prefixes"]))
    side = cfg["input"]["check_side"]
    mean = torch.tensor(cfg["preprocessing"]["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(cfg["preprocessing"]["std"]).view(1, 3, 1, 1)
    x = ((_rand_image(side) - mean) / std).to(device)
    g = side // 16
    n = g * g
    noise = torch.arange(n, dtype=torch.float32, device=device).unsqueeze(0)
    outs = {}
    with torch.inference_mode(), _autocast(device, cfg["autocast_dtype"]):
        res = model(pixel_values=x, noise=noise, interpolate_pos_encoding=True, output_hidden_states=True)
        hs = res.hidden_states
        assert len(hs) == cfg["num_layers"] + 1
        for l in cfg["check_layers"]:
            t = model.layernorm(hs[l]).float()
            assert t.shape[1] == n + 1
            outs["L%02d_patch_tokens" % l] = common.tensor_stats(t[:, 1:].reshape(1, g, g, -1))
    return {"load": load, "n_params": _n_params(model), "weights": _weight_record(cfg, paths),
            "input": {"shape": list(x.shape), "desc": "random RGB, ImageNet-normalized, mask_ratio=0, noise=arange"},
            "outputs": outs}



def load_siglip2(cfg, device):
    from transformers import SiglipVisionModel

    paths = _weights(cfg)
    wdir = os.path.dirname(paths[0])
    model, info = SiglipVisionModel.from_pretrained(wdir, local_files_only=True, dtype=torch.float32,
                                                    output_loading_info=True)
    model.eval().requires_grad_(False).to(device)
    load = _hf_loading_info(info, _count_keys(paths), allow_unexpected=tuple(cfg["allow_unexpected_prefixes"]))
    post_ln = _find_module(model, "post_layernorm")
    layers = _find_module(model, "encoder.layers")
    assert len(layers) == cfg["num_layers"]
    captured = {}
    hooks = [layers[l - 1].register_forward_hook(
        lambda m, a, out, l=l: captured.__setitem__(l, out[0] if isinstance(out, tuple) else out))
        for l in cfg["check_layers"]]
    side = cfg["input"]["check_side"]
    x = ((_rand_image(side) - 0.5) / 0.5).to(device)
    outs = {}
    with torch.inference_mode(), _autocast(device, cfg["autocast_dtype"]):
        res = model(pixel_values=x)
        g = side // 16
        for l in cfg["check_layers"]:
            t = post_ln(captured[l]).float()
            outs["L%02d_patch_tokens" % l] = common.tensor_stats(t.reshape(1, g, g, -1))
        outs["pooler_output"] = common.tensor_stats(res.pooler_output.float())
    for h in hooks:
        h.remove()
    return {"load": load, "n_params": _n_params(model), "weights": _weight_record(cfg, paths),
            "input": {"shape": list(x.shape), "desc": "random RGB, mean=std=0.5, %dx%d" % (side, side)},
            "outputs": outs}



def load_sam3(cfg, device):
    from safetensors import safe_open
    from transformers import AutoConfig, Sam3VisionModel

    paths = _weights(cfg)
    wdir = os.path.dirname(paths[0])
    side = cfg["input"]["check_side"]
    acfg = AutoConfig.from_pretrained(wdir)
    det = getattr(acfg, "detector_config", acfg)
    vcfg = copy.deepcopy(det.vision_config)
    vcfg.backbone_config.image_size = side
    model = Sam3VisionModel(vcfg)
    prefix = cfg["checkpoint_prefix"]
    state, n_total = {}, 0
    for shard in paths:
        with safe_open(shard, framework="pt", device="cpu") as fh:
            for key in fh.keys():
                n_total += 1
                if key.startswith(prefix):
                    state[key[len(prefix):]] = fh.get_tensor(key).to(torch.float32)
    load = common.strict_load(model, state)
    rope = [k for k in load["missing_keys"] if "rope" in k.lower() or "inv_freq" in k.lower()]
    load["missing_keys"] = [k for k in load["missing_keys"] if k not in rope]
    load["allowed_missing_keys"] += rope
    load["strict_match"] = not load["missing_keys"] and not load["unexpected_keys"]
    load["n_keys_in_checkpoint_file"] = n_total
    load["n_keys_with_prefix"] = len(state)
    del state
    model.eval().requires_grad_(False).to(device)
    bb = model.backbone
    captured = {}
    hooks = [bb.layers[l - 1].register_forward_hook(
        lambda m, a, out, l=l: captured.__setitem__(l, out[0] if isinstance(out, tuple) else out))
        for l in cfg["check_layers"]]
    x = ((_rand_image(side) - 0.5) / 0.5).to(device)
    outs = {}
    g = side // 14
    with torch.inference_mode(), _autocast(device, cfg["autocast_dtype"]):
        bb(x)
        for l in cfg["check_layers"]:
            outs["L%02d_tokens" % l] = common.tensor_stats(captured[l].float().reshape(1, g, g, -1))
    for h in hooks:
        h.remove()
    return {"load": load, "n_params": _n_params(model), "weights": _weight_record(cfg, paths),
            "input": {"shape": list(x.shape), "desc": "random RGB, mean=std=0.5, %dx%d" % (side, side)},
            "outputs": outs}



def load_moge2(cfg, device):
    import warnings

    _add_path("MOGE_PYLIB", required=False)
    _add_path("MOGE_REPO")
    from moge.model.v2 import MoGeModel

    paths = _weights(cfg)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = MoGeModel.from_pretrained(paths[0])
    warn = [str(w.message)[:300] for w in caught]
    ck = torch.load(paths[0], map_location="cpu", weights_only=True)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    probe = MoGeModel(**ck["model_config"]) if isinstance(ck, dict) and "model_config" in ck else None
    load = common.strict_load(probe, sd) if probe is not None else {"strict_match": False, "note": "no model_config"}
    load["from_pretrained_warnings"] = warn
    bad = [w for w in warn if "encoder" in w and "absent" in w]
    if bad:
        load["strict_match"] = False
    del probe, sd, ck
    model = model.to(device).to(torch.float32).eval().requires_grad_(False)
    bb = model.encoder.backbone
    side = cfg["input"]["check_side"]
    mean = torch.tensor(cfg["preprocessing"]["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(cfg["preprocessing"]["std"]).view(1, 3, 1, 1)
    x = ((_rand_image(side) - mean) / std).to(device)
    g = side // 14
    outs = {}
    with torch.inference_mode():
        feats = bb.get_intermediate_layers(x, n=[l - 1 for l in cfg["check_layers"]], return_class_token=True, norm=True)
        for l, (f, c) in zip(cfg["check_layers"], feats):
            outs["L%02d_patch_tokens" % l] = common.tensor_stats(f.float().reshape(1, g, g, -1))
    return {"load": load, "n_params": _n_params(model), "weights": _weight_record(cfg, paths),
            "input": {"shape": list(x.shape), "desc": "random RGB, ImageNet-normalized, %dx%d, fp32" % (side, side)},
            "outputs": outs}



def load_vggt(cfg, device):
    from safetensors.torch import load_file

    _add_path("VGGT_REPO")
    from vggt.models.aggregator import Aggregator

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    paths = _weights(cfg)
    agg = Aggregator(img_size=518, patch_size=14, embed_dim=1024)
    sd = load_file(paths[0])
    agg_sd = {k[len("aggregator."):]: v for k, v in sd.items() if k.startswith("aggregator.")}
    load = common.strict_load(agg, agg_sd)
    load["n_keys_in_checkpoint_file"] = len(sd)
    load["n_keys_with_prefix"] = len(agg_sd)
    load["not_loaded_prefixes"] = sorted({k.split(".")[0] for k in sd if not k.startswith("aggregator.")})
    del sd, agg_sd
    agg = agg.to(device).to(torch.float32).eval().requires_grad_(False)
    agg.cached_layer_indices = {i - 1 for i in cfg["check_layers"]}
    captured = {}
    hk = agg.patch_embed.register_forward_hook(lambda m, a, out: captured.__setitem__("enc", out["x_norm_patchtokens"]))
    side = cfg["input"]["check_side"]
    x = _rand_image(side).to(device)
    g = side // 14
    psi_expected = 5
    outs = {}
    with torch.inference_mode(), torch.autocast(device_type=torch.device(device).type, enabled=False):
        out_list, psi = agg(x[:, None])
    hk.remove()
    assert int(psi) == psi_expected
    outs["enc_patch_tokens"] = common.tensor_stats(captured["enc"].float().reshape(1, g, g, -1))
    for l in cfg["check_layers"]:
        t = out_list[l - 1]
        outs["L%d_frame_global_concat" % l] = common.tensor_stats(t[:, 0, psi_expected:].float().reshape(1, g, g, -1))
    return {"load": load, "n_params": _n_params(agg), "weights": _weight_record(cfg, paths),
            "input": {"shape": [1, 1] + list(x.shape[1:]), "desc": "one random RGB view in [0,1], %dx%d, fp32" % (side, side)},
            "outputs": outs}



def load_vda(cfg, device):
    import torch.nn.functional as F

    _add_path("VDA_REPO")
    _add_path("VDA_PYLIB", required=False)
    from video_depth_anything.video_depth import VideoDepthAnything

    torch.manual_seed(108)
    paths = _weights(cfg)
    m = VideoDepthAnything(encoder="vitb", features=128, out_channels=[96, 192, 384, 768], metric=False)
    ck = torch.load(paths[0], map_location="cpu", weights_only=True)
    load = common.strict_load(m, ck)
    rec_stream = None
    try:
        from video_depth_anything.video_depth_stream import VideoDepthAnything as VDAStream
        ms = VDAStream(encoder="vitb", features=128, out_channels=[96, 192, 384, 768])
        rec_stream = common.strict_load(ms, ck)
        del ms
    except Exception as e:
        rec_stream = {"error": "%s: %s" % (type(e).__name__, e)}
    load["streaming_class"] = rec_stream
    if isinstance(rec_stream, dict) and not rec_stream.get("strict_match", False):
        load["strict_match"] = False
    del ck
    m.eval().requires_grad_(False).to(device)
    assert len(m.head.motion_modules) == 4
    side = cfg["input"]["check_side"]
    x = _rand_image(side)
    mean = torch.tensor(cfg["preprocessing"]["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(cfg["preprocessing"]["std"]).view(1, 3, 1, 1)
    x = ((x - mean) / std)[None].to(device)
    feats = {}

    def cb(name, temporal=False):
        def hook(module, args, result):
            t = result[0].permute(0, 2, 1, 3, 4).flatten(0, 1) if temporal else result
            feats[name] = t.float()
        return hook

    hs = [m.head.scratch.layer3_rn.register_forward_hook(cb("post_motion0_layer3_rn")),
          m.head.scratch.layer4_rn.register_forward_hook(cb("post_motion1_layer4_rn")),
          m.head.motion_modules[2].register_forward_hook(cb("post_motion2_path4", True)),
          m.head.motion_modules[3].register_forward_hook(cb("post_motion3_path3", True))]
    with torch.inference_mode():
        depth = m(x)
    for h in hs:
        h.remove()
    outs = {k: common.tensor_stats(v) for k, v in feats.items() if k in cfg["check_layers"]}
    outs["native_relative_depth"] = common.tensor_stats(depth.float())
    return {"load": load, "n_params": _n_params(m), "weights": _weight_record(cfg, paths),
            "input": {"shape": list(x.shape), "desc": "one random RGB frame (T=1), ImageNet-normalized, %dx%d" % (side, side)},
            "outputs": outs}


MODELS = {
    "dinov3_vits16": load_dinov3,
    "dinov3_vitb16": load_dinov3,
    "dinov3_vitl16": load_dinov3,
    "dinov3_vith16plus": load_dinov3,
    "dinov3_vit7b16": load_dinov3,
    "mae_vitl16": load_mae,
    "siglip2_base_512": load_siglip2,
    "sam3": load_sam3,
    "moge2_vitl": load_moge2,
    "vggt_1b": load_vggt,
    "video_depth_anything_vitb": load_vda,
}
