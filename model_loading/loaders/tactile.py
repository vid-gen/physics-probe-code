"""Load checks for the tactile encoders and the image/video controls evaluated on tactile inputs.

Each builder re-creates the backbone exactly as the original feature-extraction adapters did
(source file named in each function docstring), loads the weights with key matching checked,
and runs one forward pass on a single tiny input (batch 1, the paper input resolution).
Third-party code (SPARSH, V-JEPA, UniTouch, AnyTouch) is imported from a local clone at the
commit listed in configs/tactile.json; the clone location is taken from the environment
variable named in cfg["third_party"]["env_var"] (fallback: the path given relative to MODEL_ROOT).
Conda environments: touch_probe (SPARSH, image controls, V-JEPA 1, T3, random SPARSH),
touch_tvl (TVL), touch_anytouch (UniTouch, AnyTouch).
"""
import copy
import os
import sys
import warnings
from functools import partial
from types import SimpleNamespace

import torch

import common


def _repo_dir(cfg):
    tp = cfg["third_party"]
    d = os.environ.get(tp["env_var"]) or common.model_root_path(tp["default_under_model_root"])
    if not os.path.isdir(d):
        raise FileNotFoundError("third-party clone not found; set %s" % tp["env_var"])
    if d not in sys.path:
        sys.path.insert(0, d)
    return d


def _weight(cfg, i=0):
    p = common.resolve(cfg["weights"][i])
    if p is None:
        raise FileNotFoundError("cannot resolve " + cfg["weights"][i])
    return p


def _n_params(m):
    return int(sum(p.numel() for p in m.parameters()))


def _dtypes(sd):
    return sorted({str(v.dtype).replace("torch.", "") for v in sd.values() if hasattr(v, "dtype")})


def _param_dtypes(m):
    return sorted({str(p.dtype).replace("torch.", "") for p in m.parameters()})


def _fp32():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _rand_input(shape, kind, device):
    g = torch.Generator().manual_seed(0)
    if kind == "unit":
        x = torch.rand(*shape, generator=g)
    else:
        x = torch.randn(*shape, generator=g)
    return x.to(device)


def _sparsh_image(cfg, device):
    """SPARSH image ViTs (DINO S/B, DINOv2 B, MAE B, I-JEPA B).

    Original adapters: src/touch_probe/encoders.py (DINO), encoders_sparsh_dinov2.py,
    encoders_sparsh_mae.py, encoders_sparsh_ijepa.py: tactile_ssl.model.vit_<size>(img_size=224,
    in_chans=6, pos_embed_fn='sinusoidal', ...) + safetensors backbone, load_state_dict(strict=True).
    Feature: mean of forward_features()['x_norm_patchtokens'] (final LayerNorm, 196 patches).
    """
    from safetensors.torch import load_file
    _repo_dir(cfg)
    warnings.filterwarnings("ignore", message="xFormers is not available")
    import tactile_ssl.model as tm
    _fp32()
    kw = dict(cfg["build_kwargs"])
    bb = getattr(tm, cfg["arch"])(**kw)
    sd = load_file(_weight(cfg))
    if cfg.get("extra_param_masktoken") and "masktoken" in sd:
        bb.masktoken = torch.nn.Parameter(torch.zeros_like(sd["masktoken"]))
    load = common.strict_load(bb, sd)
    load["checkpoint_dtypes"] = _dtypes(sd)
    load["param_dtypes"] = _param_dtypes(bb)
    bb = bb.to(device).eval()
    shape = cfg["input"]["tensor_shape"]
    x = _rand_input(shape, "unit", device)
    with torch.no_grad():
        out = bb.forward_features(x)
    res = {"patch_mean_final": common.tensor_stats(out["x_norm_patchtokens"].mean(1))}
    if bb.num_register_tokens > 0:
        res["register_final"] = common.tensor_stats(out["x_norm_regtokens"][:, 0])
    return {"load": load, "n_params": _n_params(bb), "input": {"shape": shape, "values": "uniform[0,1) random, seed 0"},
            "outputs": res}


def _sparsh_vjepa(cfg, device):
    """SPARSH-VJEPA ViT-B, 4-frame clip [3, 4, 320, 240].

    Original adapter: src/touch_probe/encoders_sparsh_vjepa.py::build_backbone (tactile_ssl vit_base,
    num_frames=4, tubelet_size=2, sinusoidal, 1 register), strict safetensors load.
    Feature: mean over all 600 tubelet tokens of forward_features()['x_norm_patchtokens'].
    """
    from safetensors.torch import load_file
    _repo_dir(cfg)
    warnings.filterwarnings("ignore", message="xFormers is not available")
    import tactile_ssl.model as tm
    _fp32()
    bb = tm.vit_base(**cfg["build_kwargs"])
    sd = load_file(_weight(cfg))
    load = common.strict_load(bb, sd)
    load["checkpoint_dtypes"] = _dtypes(sd)
    bb = bb.to(device).eval()
    shape = cfg["input"]["tensor_shape"]
    x = _rand_input(shape, "unit", device)
    with torch.no_grad():
        out = bb.forward_features(x)
    return {"load": load, "n_params": _n_params(bb), "input": {"shape": shape, "values": "uniform[0,1) random, seed 0"},
            "outputs": {"patch_mean_final": common.tensor_stats(out["x_norm_patchtokens"].mean(1)),
                        "n_tokens": {"shape": list(out["x_norm_patchtokens"].shape)}}}


def _random_sparsh(cfg, device):
    """Random-initialised SPARSH-DINO ViT-B (no pretrained weights).

    Original adapter: src/touch_probe/encoders_randsparsh.py: torch.manual_seed(0) immediately before
    tactile_ssl.model.vit_base(img_size=224, in_chans=6, pos_embed_fn='sinusoidal', num_register_tokens=1).
    The original run saved that state dict once and reloaded it; if that file is available it is
    compared tensor-by-tensor with the freshly seeded initialisation.
    """
    _repo_dir(cfg)
    warnings.filterwarnings("ignore", message="xFormers is not available")
    import tactile_ssl.model as tm
    _fp32()
    torch.manual_seed(0)
    bb = tm.vit_base(**cfg["build_kwargs"])
    load = {"n_keys_in_checkpoint": 0, "missing_keys": [], "unexpected_keys": [], "allowed_missing_keys": [],
            "allowed_unexpected_keys": [], "strict_match": True, "note": "random initialisation, seed 0; no weights loaded"}
    saved = [common.resolve(l) for l in cfg.get("reference_state_dict", [])]
    if saved and saved[0] is not None:
        ref = torch.load(saved[0], map_location="cpu", weights_only=True)
        cur = bb.state_dict()
        same_keys = sorted(ref) == sorted(cur)
        max_diff = max(float((ref[k].float() - cur[k].float()).abs().max()) for k in cur) if same_keys else None
        load["reference_state_dict_same_keys"] = same_keys
        load["reference_state_dict_max_abs_diff"] = max_diff
        load["strict_match"] = bool(same_keys and max_diff == 0.0)
    else:
        load["reference_state_dict_found"] = False
    bb = bb.to(device).eval()
    shape = cfg["input"]["tensor_shape"]
    x = _rand_input(shape, "unit", device)
    with torch.no_grad():
        out = bb.forward_features(x)
    return {"load": load, "n_params": _n_params(bb), "input": {"shape": shape, "values": "uniform[0,1) random, seed 0"},
            "outputs": {"patch_mean_final": common.tensor_stats(out["x_norm_patchtokens"].mean(1))}}


def _tvl(cfg, device):
    """TVL tactile encoder ViT-B/16.

    Original adapter: src/touch_probe/encoders_tvl.py: timm.create_model('vit_base_patch16_224',
    pretrained=False, num_classes=768, global_pool='avg', drop_rate=0, drop_path_rate=0); checkpoint
    ['model'] tensors with prefix 'tactile_encoder.' (prefix stripped), strict load; the contrastive
    'logit_scale' entry is the only dropped key. Feature 'patch_mean' = forward_head(pre_logits=True)
    = fc_norm(mean of the 196 patch tokens).
    """
    import timm
    _fp32()
    m = timm.create_model(cfg["timm_model"], pretrained=False, **cfg["build_kwargs"])
    ck = torch.load(_weight(cfg), map_location="cpu", weights_only=False)
    msd = ck["model"]
    pre = cfg["state_dict_prefix"]
    sd = {k[len(pre):]: v for k, v in msd.items() if k.startswith(pre)}
    dropped = sorted(k for k in msd if not k.startswith(pre))
    load = common.strict_load(m, sd)
    load["dropped_checkpoint_keys"] = dropped
    load["checkpoint_dtypes"] = _dtypes(sd)
    del ck, msd
    m = m.to(device).eval()
    shape = cfg["input"]["tensor_shape"]
    x = _rand_input(shape, "normal", device)
    with torch.no_grad():
        tok = m.forward_features(x)
        pooled = m.forward_head(tok, pre_logits=True)
    return {"load": load, "n_params": _n_params(m), "input": {"shape": shape, "values": "standard normal random, seed 0"},
            "outputs": {"patch_mean_final": common.tensor_stats(pooled), "cls_final": common.tensor_stats(tok[:, 0]),
                        "head": common.tensor_stats(m.head(pooled))}}


def _unitouch(cfg, device):
    """UniTouch touch encoder ViT-L/14 (ImageBind-style touch branch).

    Original adapter: src/touch_probe/encoders_unitouch.py: ImageBind.models.x2touch_model_part.
    ImageBindModel(..., out_embed_dim=1024, modality_list=['touch']); weights = ckpt['state_dict']
    keys containing '.touch.' with the 6-character 'model.' prefix stripped, strict load.
    Feature 'patch_mean' = mean over the 256 patch tokens of the head LayerNorm applied to the trunk output.
    """
    _repo_dir(cfg)
    from ImageBind.models.x2touch_model_part import ImageBindModel, ModalityType
    _fp32()
    torch.manual_seed(0)
    m = ImageBindModel(**cfg["build_kwargs"])
    ck = torch.load(_weight(cfg), map_location="cpu", mmap=True, weights_only=True)
    sd = {k[6:]: v.clone() for k, v in ck["state_dict"].items() if ".touch." in k or k.endswith(".touch")}
    n_all = len(ck["state_dict"])
    del ck
    load = common.strict_load(m, sd)
    load["n_keys_full_checkpoint"] = n_all
    load["checkpoint_dtypes"] = _dtypes(sd)
    derived = [common.resolve(l) for l in cfg.get("derived_state_dict", [])]
    if derived and derived[0] is not None:
        ref = torch.load(derived[0], map_location="cpu", weights_only=True)
        same = sorted(ref) == sorted(sd) and all(torch.equal(ref[k], sd[k]) for k in sd)
        load["derived_touch_only_state_dict_identical"] = bool(same)
        del ref
    m = m.to(device).eval()
    T = ModalityType.TOUCH
    shape = cfg["input"]["tensor_shape"]
    x = _rand_input(shape, "normal", device)
    with torch.no_grad():
        pre = m.modality_preprocessors[T](**{T: x})
        tok = m.modality_trunks[T](**pre["trunk"])
        head = m.modality_heads[T]
        emb = m.modality_postprocessors[T](head(tok, **pre["head"]))
        ln = head[0](tok)
    return {"load": load, "n_params": _n_params(m), "input": {"shape": shape, "values": "standard normal random, seed 0"},
            "outputs": {"patch_mean_final": common.tensor_stats(ln[:, 1:].mean(1)), "head_embedding": common.tensor_stats(emb)}}


def _anytouch(cfg, device):
    """AnyTouch ViT-L/14 with DIGIT sensor token.

    Original adapter: src/touch_probe/encoders_anytouch.py (follows the official main_probe.py with
    --use_same_patchemb --use_sensor_token --load_from_align): model.linear_probe.TactileProbe(args,
    AutoConfig(CLIP-ViT-L-14-DataComp.XL-s13B-b90K/config.json), 1, False, 1); checkpoint keys with
    touch_model / touch_projection / sensor_token ('touch_mae_model.' stripped; video_patch_embedding
    mapped to touch_model.embeddings.patch_embedding). Only the unused linear-probe 'head.*' keeps its
    seed-0 initialisation. Feature 'patch_mean' = touch_projection(last_hidden_state)[:, 6:].mean
    (CLS and the 5 sensor tokens dropped), 768-d.
    """
    d = _repo_dir(cfg)
    from transformers import AutoConfig
    from model.linear_probe import TactileProbe
    _fp32()
    args = SimpleNamespace(**cfg["probe_args"])
    config = AutoConfig.from_pretrained(os.path.join(d, cfg["clip_config_in_repo"]))
    torch.manual_seed(0)
    m = TactileProbe(args, config, 1, False, 1)
    sd = torch.load(_weight(cfg), map_location="cpu", weights_only=False)["model"]
    new = {}
    for key, item in sd.items():
        if "touch_model" in key or "touch_projection" in key or "sensor_token" in key and "sensor_token_proj" not in key:
            new[key.replace("touch_mae_model.", "")] = copy.deepcopy(item)
        if "video_patch_embedding" in key:
            nk = key.replace("touch_mae_model.", "")
            new[nk.replace("video_patch_embedding", "touch_model.embeddings.patch_embedding")] = copy.deepcopy(item)
    n_ckpt = len(sd)
    del sd
    load = common.strict_load(m, new, allow_missing=tuple(cfg.get("allow_missing", ())))
    load["checkpoint_dtypes"] = _dtypes(new)
    load["n_keys_full_checkpoint"] = n_ckpt
    m = m.to(device).eval()
    shape = cfg["input"]["tensor_shape"]
    x = _rand_input(shape, "normal", device)
    with torch.no_grad():
        v = x.unsqueeze(1).repeat(1, 3, 1, 1, 1)
        st = torch.full((v.shape[0],), int(cfg["sensor_token_index"]), dtype=torch.long, device=v.device)
        o = m.touch_model(v, sensor_type=st)
        pm = m.touch_projection(o.last_hidden_state)[:, 6:, :].mean(dim=1)
        cls = m.touch_projection(o.pooler_output)
    return {"load": load, "n_params": _n_params(m), "input": {"shape": shape, "values": "standard normal random, seed 0"},
            "outputs": {"patch_mean_final": common.tensor_stats(pm), "cls_projected": common.tensor_stats(cls)}}


def _t3(cfg, device):
    """T3-Large: DIGIT encoder (6 timm Blocks) + shared trunk (9 timm Blocks + final LayerNorm), D=1024, 8 heads.

    Original adapter: src/touch_probe/encoders_t3.py (architecture re-built from t3/models/encoder.py
    ViTEncoder and t3/models/trunk.py TransformerTrunk with timm Block; no T3 package import).
    Both .pth files are loaded strict. Feature 'patch_mean' = norm(trunk output)[:, 1:].mean.
    """
    from timm.layers import PatchEmbed
    from timm.models.vision_transformer import Block
    from torch import nn
    _fp32()
    D, H, LE, LT = cfg["dim"], cfg["heads"], cfg["encoder_blocks"], cfg["trunk_blocks"]

    class Enc(nn.Module):
        def __init__(self):
            super().__init__()
            nl = partial(nn.LayerNorm, eps=1e-6)
            self.patch_embed = PatchEmbed(img_size=224, patch_size=16, in_chans=3, embed_dim=D)
            self.cls_token = nn.Parameter(torch.zeros(1, 1, D))
            self.pos_embed = nn.Parameter(torch.zeros(1, 197, D))
            self.blocks = nn.ModuleList([Block(D, H, 4.0, qkv_bias=True, norm_layer=nl) for _ in range(LE)])

        def forward(self, x):
            x = self.patch_embed(x)
            x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1) + self.pos_embed
            for b in self.blocks:
                x = b(x)
            return x

    class Trunk(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([Block(D, H, 4.0, qkv_bias=True, norm_layer=nn.LayerNorm) for _ in range(LT)])
            self.norm = nn.LayerNorm(D)

        def forward(self, x):
            for b in self.blocks:
                x = b(x)
            return self.norm(x)

    enc, trunk = Enc(), Trunk()
    sd1 = torch.load(_weight(cfg, 0), map_location="cpu", weights_only=True)
    sd2 = torch.load(_weight(cfg, 1), map_location="cpu", weights_only=True)
    l1 = common.strict_load(enc, sd1)
    l2 = common.strict_load(trunk, sd2)
    l1["checkpoint_dtypes"], l2["checkpoint_dtypes"] = _dtypes(sd1), _dtypes(sd2)
    del sd1, sd2
    load = {"encoder": l1, "trunk": l2,
            "n_keys_in_checkpoint": l1["n_keys_in_checkpoint"] + l2["n_keys_in_checkpoint"],
            "missing_keys": l1["missing_keys"] + l2["missing_keys"],
            "unexpected_keys": l1["unexpected_keys"] + l2["unexpected_keys"],
            "strict_match": l1["strict_match"] and l2["strict_match"]}
    enc, trunk = enc.to(device).eval(), trunk.to(device).eval()
    shape = cfg["input"]["tensor_shape"]
    x = _rand_input(shape, "normal", device)
    with torch.no_grad():
        h = trunk(enc(x))
    return {"load": load, "n_params": _n_params(enc) + _n_params(trunk),
            "input": {"shape": shape, "values": "standard normal random, seed 0"},
            "outputs": {"patch_mean_final": common.tensor_stats(h[:, 1:].mean(1)), "cls_final": common.tensor_stats(h[:, 0])}}


def _hf_image(cfg, device):
    """Image DINOv2 ViT-B/14, MAE ViT-B/16, I-JEPA ViT-H/14 via transformers.

    Original adapter: src/touch_probe/encoders_s2_hf.py: {Dinov2Model, ViTMAEModel, IJepaModel}
    .from_pretrained(<dir>, output_loading_info=True) (MAE with mask_ratio=0 and a fixed identity
    noise so no patch is shuffled or dropped); missing keys are an error, MAE decoder keys are
    unexpected and unused. Feature = mean over patch tokens (CLS excluded for DINOv2/MAE) of
    last_hidden_state (final LayerNorm); intermediate block k uses the same final LayerNorm.
    """
    import transformers as tf
    _fp32()
    kind = cfg["hf_class"]
    cls = getattr(tf, kind)
    p = _weight(cfg)
    mdir = os.path.dirname(p)
    kw = dict(cfg.get("from_pretrained_kwargs", {}))
    model, info = cls.from_pretrained(mdir, output_loading_info=True, **kw)
    missing = list(info.get("missing_keys", []))
    unexpected = list(info.get("unexpected_keys", []))
    allow_u = tuple(cfg.get("allow_unexpected", ()))
    load = {"n_keys_in_checkpoint": None,
            "missing_keys": missing + list(info.get("mismatched_keys", [])),
            "unexpected_keys": [k for k in unexpected if not k.startswith(allow_u)],
            "allowed_missing_keys": [],
            "allowed_unexpected_keys": [k for k in unexpected if k.startswith(allow_u)],
            "loader": "transformers %s.from_pretrained(output_loading_info=True)" % kind}
    load["n_allowed_unexpected_keys"] = len(load["allowed_unexpected_keys"])
    load["allowed_unexpected_keys"] = sorted({".".join(k.split(".")[:2]) for k in load["allowed_unexpected_keys"]})
    load["strict_match"] = not load["missing_keys"] and not load["unexpected_keys"]
    load["param_dtypes"] = _param_dtypes(model)
    model = model.to(device).eval()
    shape = cfg["input"]["tensor_shape"]
    x = _rand_input(shape, "normal", device)
    fkw = {}
    if kind == "ViTMAEModel":
        n = (shape[-1] // model.config.patch_size) ** 2
        fkw["noise"] = torch.arange(n, device=x.device, dtype=torch.float32).expand(shape[0], n)
    with torch.no_grad():
        out = model(pixel_values=x, output_hidden_states=True, **fkw)
    npre = int(cfg["n_prefix_tokens"])
    nb = model.config.num_hidden_layers
    k_mid = int(cfg["layers"][0])
    res = {"patch_mean_final": common.tensor_stats(out.last_hidden_state[:, npre:].mean(1)),
           "patch_mean_L%d" % k_mid: common.tensor_stats(model.layernorm(out.hidden_states[k_mid])[:, npre:].mean(1)),
           "n_tokens": {"shape": list(out.last_hidden_state.shape)}}
    if kind == "ViTMAEModel":
        res["mae_identity_order"] = {"ok": bool(torch.equal(out.ids_restore[0], torch.arange(out.ids_restore.shape[1], device=x.device)))}
    if kind == "Dinov2Model":
        res["num_register_tokens"] = {"value": int(getattr(model.config, "num_register_tokens", 0))}
    return {"load": load, "n_params": _n_params(model), "input": {"shape": shape, "values": "standard normal random, seed 0"},
            "outputs": res, "num_hidden_layers": nb}


def _vjepa1(cfg, device):
    """V-JEPA 1 ViT-L/16, official checkpoint, single image repeated 16 times.

    Original adapter: src/touch_probe/encoders_vjepa1.py, following jepa
    evals/image_classification_frozen/eval.py::init_model: src.models.vision_transformer.vit_large(
    img_size=224, patch_size=16, num_frames=16, tubelet_size=2, uniform_power=True, use_sdpa=True,
    out_layers=[...]); weights = checkpoint['target_encoder'] with 'module.'/'backbone.' stripped,
    strict load. Feature = mean over all 1568 tokens of norm(block_k output).
    """
    _repo_dir(cfg)
    import src.models.vision_transformer as vit
    _fp32()
    layers = [int(k) for k in cfg["layers"]]
    bb = vit.vit_large(out_layers=[k - 1 for k in layers], **cfg["build_kwargs"])
    ck = torch.load(_weight(cfg), map_location="cpu", weights_only=False)
    sd = {k.replace("module.", "").replace("backbone.", ""): v for k, v in ck["target_encoder"].items()}
    epoch = ck.get("epoch")
    del ck
    load = common.strict_load(bb, sd)
    load["checkpoint_epoch"] = epoch
    load["checkpoint_entry"] = "target_encoder"
    load["checkpoint_dtypes"] = _dtypes(sd)
    bb = bb.to(device).eval()
    shape = cfg["input"]["tensor_shape"]
    x = _rand_input(shape, "normal", device)
    with torch.no_grad():
        v = x.unsqueeze(2).repeat(1, 1, int(cfg["repeat_frames"]), 1, 1)
        outs = bb(v)
    res = {("patch_mean_L%d" % k): common.tensor_stats(o.mean(1)) for k, o in zip(layers, outs)}
    res["n_tokens"] = {"shape": list(outs[-1].shape)}
    return {"load": load, "n_params": _n_params(bb), "input": {"shape": shape, "repeated_frames": cfg["repeat_frames"],
            "values": "standard normal random, seed 0"}, "outputs": res}


MODELS = {
    "sparsh_dino_vits": _sparsh_image,
    "sparsh_dino_vitb": _sparsh_image,
    "sparsh_dinov2_vitb": _sparsh_image,
    "sparsh_mae_vitb": _sparsh_image,
    "sparsh_ijepa_vitb": _sparsh_image,
    "sparsh_vjepa_vitb": _sparsh_vjepa,
    "tvl_vitb": _tvl,
    "unitouch_vitl14": _unitouch,
    "anytouch_vitl14": _anytouch,
    "t3_large": _t3,
    "dinov2_vitb14_tactile": _hf_image,
    "mae_vitb16_tactile": _hf_image,
    "ijepa_vith14_tactile": _hf_image,
    "vjepa1_vitl16_tactile": _vjepa1,
    "random_sparsh_dino_vitb": _random_sparsh,
}
