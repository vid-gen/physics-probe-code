"""Load checks for the video encoders (V-JEPA 2, V-JEPA 2.1, VideoMAEv2, VideoPrism, Qwen3-VL vision tower).

Construction and loading mirror the released feature-extraction wrappers (venc/vjepa.py, venc/videomae.py,
venc/videoprism_jax.py, venc/qwen.py) and the native-predictor core (V-JEPA 2.1 predictor):
  * V-JEPA 2: transformers VJEPA2Model.from_pretrained; any missing/unexpected/mismatched key is an error.
  * V-JEPA 2.1: official repo app/vjepa_2_1 (VJEPA2_REPO, commit in config), parameters on meta, strict+assign load.
  * VideoMAEv2: official models/modeling_finetune.py (VIDEOMAEV2_REPO), strict+assign load of checkpoint['module'].
  * VideoPrism: official JAX package; parameter tree compared with the model's own initialised tree.
  * Qwen3-VL: Qwen3VLVisionModel(Qwen3VLVisionConfig(vision_config)) strict load of the vision-only tensors.
Third-party repos are not shipped; set VJEPA2_REPO / VIDEOMAEV2_REPO to clones at the pinned commits.
"""
import contextlib
import importlib.util
import json
import os
import sys
import types

import numpy as np
import torch

import common

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@contextlib.contextmanager
def empty_parameters():
    register = torch.nn.Module.register_parameter

    def on_register(module, name, parameter):
        if parameter is not None:
            parameter = torch.nn.Parameter(parameter.to("meta"), requires_grad=parameter.requires_grad)
        register(module, name, parameter)

    torch.nn.Module.register_parameter = on_register
    try:
        yield
    finally:
        torch.nn.Module.register_parameter = register


def _weights_dir(cfg, key="weights_dir"):
    p = common.resolve(cfg[key], download=False) if key in cfg else None
    if p is None and "hf_repo" in cfg:
        p = common.resolve_hf_dir(cfg["hf_repo"], cfg["revision"])
    if p is None:
        raise FileNotFoundError("weights not found for " + cfg.get("hf_repo", str(cfg.get("weights"))))
    return p


def _weight_file(cfg):
    p = common.resolve(cfg["weights"][0], download=False)
    if p is None and "hf_repo" in cfg:
        p = common.resolve("hf:%s@%s:%s" % (cfg["hf_repo"], cfg["revision"], cfg["hf_filename"]))
    if p is None:
        raise FileNotFoundError("weights not found: " + cfg["weights"][0])
    return p


def _repo(cfg):
    tp = cfg["third_party_repo"]
    p = os.environ.get(tp["env"])
    if not p or not os.path.isdir(p):
        raise FileNotFoundError("set %s to a clone of %s at commit %s" % (tp["env"], tp["url"], tp["commit"]))
    return p


def _clip(frames, res, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(frames, 3, res, res, generator=g)


def _norm(x01):
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x01 - mean) / std


def _hook_blocks(blocks, wanted, store):
    handles = []
    for i in wanted:
        def hook(_m, _inp, out, i=i):
            z = out[0] if isinstance(out, (tuple, list)) else out
            store["block_%02d" % i] = common.tensor_stats(z)
        handles.append(blocks[i].register_forward_hook(hook))
    return handles


def _autocast(device):
    return torch.autocast("cuda" if device.startswith("cuda") else "cpu", dtype=torch.bfloat16)


def _nparams(m):
    return int(sum(p.numel() for p in m.parameters()))


def _true_grid_position_ids(self, x, masks=None):
    t, h, w = self._venc_true_grid
    ids = torch.arange(x.size(1), device=x.device)
    if t * h * w != x.size(1):
        raise RuntimeError("token count %d != grid %dx%dx%d" % (x.size(1), t, h, w))
    tpf = h * w
    frame_ids = ids // tpf
    rem = ids - tpf * frame_ids
    height_ids = rem // w
    width_ids = rem - w * height_ids
    return frame_ids, height_ids, width_ids


def load_vjepa2_hf(cfg, device):
    from transformers import VJEPA2Model
    d = _weights_dir(cfg)
    model, info = VJEPA2Model.from_pretrained(d, dtype=torch.float32, attn_implementation="sdpa", output_loading_info=True)
    bad = {k: list(v) for k, v in info.items() if k in ("missing_keys", "unexpected_keys", "mismatched_keys") and v}
    load = {"loader": "transformers VJEPA2Model.from_pretrained", "missing_keys": bad.get("missing_keys", []),
            "unexpected_keys": bad.get("unexpected_keys", []), "mismatched_keys": bad.get("mismatched_keys", []),
            "strict_match": not bad}
    enc = model.encoder.eval().requires_grad_(False).to(device, dtype=torch.bfloat16)
    c = model.config
    t_frames, res = cfg["input"]["load_check"]["frames"], cfg["input"]["load_check"]["resolution"]
    gh = res // c.patch_size
    t_out = t_frames // c.tubelet_size
    patched = gh != c.crop_size // c.patch_size
    if patched:
        for blk in enc.layer:
            blk.attention._venc_true_grid = (t_out, gh, gh)
            blk.attention.get_position_ids = types.MethodType(_true_grid_position_ids, blk.attention)
    x = _norm(_clip(t_frames, res)).to(device)
    outs = {}
    hs = _hook_blocks(enc.layer, cfg["check_layers"], outs)
    with torch.inference_mode(), _autocast(device):
        h = enc.embeddings(x[None].contiguous())
        for layer in enc.layer:
            h = layer(h, position_mask=None)[0]
    for hd in hs:
        hd.remove()
    return {"load": load, "n_params": _nparams(model), "config": {"crop_size": c.crop_size, "patch_size": c.patch_size,
            "tubelet_size": c.tubelet_size, "num_hidden_layers": c.num_hidden_layers, "hidden_size": c.hidden_size},
            "rope_true_grid_patch": patched,
            "input": {"shape": [1, t_frames, 3, res, res], "desc": "uniform random RGB in [0,1], ImageNet-normalised"},
            "outputs": outs}


def _vjepa21_modules(cfg):
    repo = _repo(cfg)
    sys.dont_write_bytecode = True
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from app.vjepa_2_1.models import vision_transformer, predictor
    return vision_transformer, predictor


def _clean(sd):
    return {k.replace("module.", "").replace("backbone.", ""): v for k, v in sd.items()}


def load_vjepa21(cfg, device):
    vit21, pred_mod = _vjepa21_modules(cfg)
    kw = dict(cfg["constructor_kwargs"])
    kw["img_size"] = tuple(kw["img_size"])
    with empty_parameters():
        enc = getattr(vit21, cfg["arch"])(**kw)
    payload = torch.load(_weight_file(cfg), map_location="cpu", weights_only=True, mmap=True)
    top = sorted(payload.keys())
    sd = _clean(payload[cfg["checkpoint_key"]])
    res = enc.load_state_dict(sd, strict=True, assign=True)
    load = {"loader": "app.vjepa_2_1 %s, strict=True, assign=True" % cfg["arch"], "checkpoint_key": cfg["checkpoint_key"],
            "checkpoint_top_keys": top, "n_keys_in_checkpoint": len(sd), "missing_keys": list(res.missing_keys),
            "unexpected_keys": list(res.unexpected_keys)}
    load["strict_match"] = not load["missing_keys"] and not load["unexpected_keys"]
    enc.eval().requires_grad_(False).to(device, dtype=torch.bfloat16)
    rec = {"load": load, "n_params": _nparams(enc)}
    t_frames, r = cfg["input"]["load_check"]["frames"], cfg["input"]["load_check"]["resolution"]
    x = _norm(_clip(t_frames, r)).permute(1, 0, 2, 3)[None].to(device)
    outs = {}
    hs = _hook_blocks(enc.blocks, cfg["check_layers"], outs)
    with torch.inference_mode(), _autocast(device):
        y = enc(x, masks=None)
    for hd in hs:
        hd.remove()
    outs["encoder_output"] = common.tensor_stats(y)
    img = _norm(_clip(1, r, seed=1)).permute(1, 0, 2, 3)[None].to(device)
    with torch.inference_mode(), _autocast(device):
        yi = enc(img, masks=None)
    outs["image_path_output"] = common.tensor_stats(yi)
    rec["input"] = {"video_shape": list(x.shape), "image_shape": list(img.shape),
                    "desc": "uniform random RGB in [0,1], ImageNet-normalised; (B,C,T,H,W)"}
    if "predictor" in cfg:
        pc = cfg["predictor"]
        kw = dict(pc["kwargs"])
        kw["img_size"] = tuple(kw["img_size"])
        with empty_parameters():
            pred = pred_mod.vit_predictor(**kw)
        psd = _clean(payload[pc["checkpoint_key"]])
        pres = pred.load_state_dict(psd, strict=True, assign=True)
        pred.eval().requires_grad_(False).to(device, dtype=torch.bfloat16)
        load["predictor"] = {"n_keys_in_checkpoint": len(psd), "missing_keys": list(pres.missing_keys),
                             "unexpected_keys": list(pres.unexpected_keys)}
        load["strict_match"] = load["strict_match"] and not pres.missing_keys and not pres.unexpected_keys
        rec["n_params_predictor"] = _nparams(pred)
        x4 = _norm(_clip(4, r, seed=2)).permute(1, 0, 2, 3)[None].to(device)
        sp = (r // 16) ** 2
        ctx = torch.arange(0, sp, device=device)[None]
        fut = torch.arange(sp, 2 * sp, device=device)[None]
        with torch.inference_mode(), _autocast(device):
            z = enc(x4, masks=[ctx])
            p, _ = pred(z, [ctx], [fut], mask_index=1)
        outs["predictor_output"] = common.tensor_stats(p)
        rec["input"]["predictor_clip_shape"] = list(x4.shape)
    del payload
    rec["outputs"] = outs
    return rec


def load_videomaev2(cfg, device):
    import torch.nn.functional as F
    repo = _repo(cfg)
    sys.dont_write_bytecode = True
    path = os.path.join(repo, cfg["third_party_repo"]["file"])
    spec = importlib.util.spec_from_file_location("videomaev2_modeling_finetune", path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    with empty_parameters():
        enc = getattr(m, cfg["arch"])(**cfg["constructor_kwargs"])
    payload = torch.load(_weight_file(cfg), map_location="cpu", weights_only=True, mmap=True)
    key = "module" if "module" in payload else "model"
    res = enc.load_state_dict(payload[key], strict=True, assign=True)
    load = {"loader": "official modeling_finetune.%s strict=True, assign=True" % cfg["arch"], "checkpoint_key": key,
            "checkpoint_top_keys": sorted(payload.keys()), "n_keys_in_checkpoint": len(payload[key]),
            "missing_keys": list(res.missing_keys), "unexpected_keys": list(res.unexpected_keys)}
    load["strict_match"] = not load["missing_keys"] and not load["unexpected_keys"]
    del payload
    enc.eval().requires_grad_(False).to(device, dtype=torch.bfloat16)

    def sdpa_forward(self, x):
        B, N, C = x.shape
        qkv_bias = None
        if self.q_bias is not None:
            qkv_bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias, requires_grad=False), self.v_bias))
        qkv = F.linear(input=x, weight=self.qkv.weight, bias=qkv_bias)
        qkv = qkv.reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], scale=self.scale)
        return self.proj_drop(self.proj(x.transpose(1, 2).reshape(B, N, -1)))

    for b in enc.blocks:
        b.attn.forward = types.MethodType(sdpa_forward, b.attn)
    t_frames, r = cfg["input"]["load_check"]["frames"], cfg["input"]["load_check"]["resolution"]
    x = _norm(_clip(t_frames, r)).permute(1, 0, 2, 3)[None].to(device)
    outs = {}
    hs = _hook_blocks(enc.blocks, cfg["check_layers"], outs)
    with torch.inference_mode(), _autocast(device):
        y = enc.forward_features(x) if hasattr(enc, "forward_features") else enc(x)
    for hd in hs:
        hd.remove()
    outs["forward_features"] = common.tensor_stats(y)
    return {"load": load, "n_params": _nparams(enc),
            "input": {"shape": list(x.shape), "desc": "uniform random RGB in [0,1], ImageNet-normalised; native 16x224"},
            "outputs": outs}


def load_videoprism(cfg, device):
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import jax
    import jax.numpy as jnp
    import videoprism.models as vp
    jax.config.update("jax_default_matmul_precision", "highest")
    model = vp.get_model(cfg["model_name"], fprop_dtype=jnp.bfloat16)
    state = vp.load_pretrained_weights(cfg["model_name"], checkpoint_path=_weight_file(cfg))
    t_frames, r = cfg["input"]["load_check"]["frames"], cfg["input"]["load_check"]["resolution"]
    x = np.asarray(_clip(t_frames, r).permute(0, 2, 3, 1)[None].numpy(), dtype=np.float32)
    ref = jax.eval_shape(lambda v: model.init(jax.random.PRNGKey(0), v, train=False), jnp.asarray(x))
    flat_ref = {jax.tree_util.keystr(k): tuple(v.shape) for k, v in jax.tree_util.tree_flatten_with_path(ref)[0]}
    flat_ld = {jax.tree_util.keystr(k): tuple(v.shape) for k, v in jax.tree_util.tree_flatten_with_path(state)[0]}
    missing = sorted(set(flat_ref) - set(flat_ld))
    unexpected = sorted(set(flat_ld) - set(flat_ref))
    mismatched = sorted(k for k in set(flat_ref) & set(flat_ld) if flat_ref[k] != flat_ld[k])
    load = {"loader": "videoprism.models.get_model + load_pretrained_weights(npz)", "n_keys_in_checkpoint": len(flat_ld),
            "missing_keys": missing, "unexpected_keys": unexpected, "mismatched_keys": mismatched,
            "strict_match": not (missing or unexpected or mismatched)}
    emb, _ = model.apply(state, jnp.asarray(x), train=False)
    emb = torch.from_numpy(np.asarray(emb.astype(jnp.float32)))
    n_params = int(sum(int(np.prod(v.shape)) for v in jax.tree_util.tree_leaves(state)))
    return {"load": load, "n_params": n_params, "jax_version": jax.__version__, "jax_backend": jax.default_backend(),
            "input": {"shape": list(x.shape), "desc": "uniform random RGB in [0,1], no normalisation, (B,T,H,W,C)"},
            "outputs": {"final_embeddings": common.tensor_stats(emb)}}


def load_qwen3vl(cfg, device):
    from safetensors.torch import load_file
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
    d = common.resolve(cfg["weights_dir"], download=False)
    if d is None:
        raise FileNotFoundError("vision-only weights not found; rebuild with tools/extract_qwen3vl_vision.py")
    cfg_all = json.load(open(os.path.join(d, "config.json")))
    config = Qwen3VLVisionConfig(**cfg_all["vision_config"])
    config._attn_implementation = "sdpa"
    model = Qwen3VLVisionModel(config)
    sd = load_file(os.path.join(d, "vision_only.safetensors"))
    load = common.strict_load(model, sd)
    load["loader"] = "Qwen3VLVisionModel(Qwen3VLVisionConfig(**vision_config)) strict"
    model.eval().requires_grad_(False).to(device, dtype=torch.bfloat16)
    vpcfg = json.load(open(os.path.join(d, "video_preprocessor_config.json")))
    mean = torch.tensor(vpcfg.get("image_mean", [0.5] * 3)).view(1, 3, 1, 1)
    std = torch.tensor(vpcfg.get("image_std", [0.5] * 3)).view(1, 3, 1, 1)
    t_frames, r = cfg["input"]["load_check"]["frames"], cfg["input"]["load_check"]["resolution"]
    x = (_clip(t_frames, r) - mean) / std
    tps, ps, mg = config.temporal_patch_size, config.patch_size, config.spatial_merge_size
    gt, gh, gw = t_frames // tps, r // ps, r // ps
    x = x.reshape(gt, tps, 3, gh // mg, mg, ps, gw // mg, mg, ps).permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    pixels = x.reshape(gt * gh * gw, 3 * tps * ps * ps).to(device)
    grid = torch.tensor([[gt, gh, gw]], device=device)
    outs = {}
    hs = _hook_blocks(model.blocks, cfg["check_layers"], outs)
    with torch.inference_mode(), _autocast(device):
        model(pixels, grid_thw=grid)
    for hd in hs:
        hd.remove()
    return {"load": load, "n_params": _nparams(model),
            "vision_config": {k: cfg_all["vision_config"].get(k) for k in ("depth", "hidden_size", "patch_size", "spatial_merge_size", "temporal_patch_size")},
            "input": {"pixels_shape": list(pixels.shape), "grid_thw": [gt, gh, gw],
                      "desc": "uniform random RGB in [0,1], processor mean/std, official 2x2-merge packing"},
            "outputs": outs}


MODELS = {
    "vjepa2_vitl_256": load_vjepa2_hf,
    "vjepa2_vitg_256": load_vjepa2_hf,
    "vjepa21_vitb": load_vjepa21,
    "vjepa21_vitl": load_vjepa21,
    "vjepa21_vitg": load_vjepa21,
    "vjepa21_vitG": load_vjepa21,
    "videomaev2_g": load_videomaev2,
    "videoprism_l": load_videoprism,
    "qwen3vl_8b_vis": load_qwen3vl,
}
