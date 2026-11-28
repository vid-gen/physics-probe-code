"""Video-Depth-Anything-Base (VDA-B) adapter shared by the VDA-B feature readouts and the native-depth evaluation.

Layer and pooling definitions follow the Genesis VDA-B feature extractor line by line:
  candidate layers BRANCHES (128-channel feature maps after the 4 temporal modules of the DPT head):
    post_motion0_layer3_rn  = output of head.scratch.layer3_rn (temporal block 0 acts after layer_3)   392 input -> 28x28
    post_motion1_layer4_rn  = output of head.scratch.layer4_rn (temporal block 1 acts after layer_4)   -> 14x14
    post_motion2_path4      = output of head.motion_modules[2] (after refinenet4)                     -> 28x28
    post_motion3_path3      = output of head.motion_modules[3] (after refinenet3)                     -> 56x56
  optional extra candidates (include_encoder=True): DINOv2-B encoder get_intermediate_layers blocks 2/5/8/11
    (normed patch tokens, 768 channels, i.e. the DPT head input) enc_blk2/5/8/11 -> 28x28.
  pooling pool(): target = target-mask weighted spatio-temporal mean; global = mean over valid pixels (reflect padding
    excluded); delta = target mean of the second T/2 frames minus that of the first T/2 frames (T=32 -> 16/16).
  preprocessing prepare(): torch bilinear antialias resize to size x size (default 384) -> 4-pixel reflect padding
    (mask / valid region padded with 0) -> ImageNet normalisation; 32 frames = rint(linspace(0, prefix-1, 32)),
    static/terminal controls repeat the first/last frame.
  numerics: fp32 weights, CUDA autocast fp16, official PyTorch attention (no xformers), tf32 off, cudnn deterministic, batch 1.

Entry points:
  (1) video: encode_video(m, rgb, mask, mode) -- same definition as the Genesis extractor encode() (pooled 4x128
      + depth_target_mean); forward_tokens(m, x) -- unpooled feature maps (T,C,h,w) per candidate layer.
  (2) single frame: encode_single(m, frames, masks) -- every frame forwarded independently with T=1 (temporal
      attention of length 1, the same path as the first frame of official streaming).
  (3) native depth: native_depth(frames, mode=...) -- 'batch' official infer_video_depth (32-frame windows, overlap 10,
      key-frame alignment); 'stream' official video_depth_stream.infer_video_depth_one frame by frame (cached hidden
      state); 'current' every frame alone (streaming state reset before each frame, T=1); 'window' at most 32 frames
      in one forward pass (no alignment).
      Returns the raw relative depth per frame (disparity-like, unaligned, not metric) (N,H,W) float32 at input resolution."""
import os, sys, hashlib
from pathlib import Path
import numpy as np

REPO = Path(os.environ.get('VDA_REPO', 'Video-Depth-Anything'))
RUNTIME = Path(os.environ.get('VDA_RUNTIME_PKGS', 'runtime_pkgs'))
CKPT = Path(os.environ.get('MODEL_ROOT', '.')) / 'hf/misc/video_depth_anything_base_7231d0c/video_depth_anything_vitb.pth'
CKPT_SHA = '775e578e8f9431ec0496514aa466bd0a1f67c28d0f518267809f35a43c04329b'
REPO_COMMIT = '4f5ae23172ba60fd7bc11ef671cca678842c7072'
HF_REVISION = '7231d0c6e260f54f103eba5005d01f6efa4f43db'
for _p in (str(RUNTIME), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import torch.nn.functional as F

BRANCHES = ['post_motion0_layer3_rn', 'post_motion1_layer4_rn', 'post_motion2_path4', 'post_motion3_path3']
ENC_LAYERS = ['enc_blk2', 'enc_blk5', 'enc_blk8', 'enc_blk11']
MEAN = torch.tensor([.485, .456, .406])[None, :, None, None]
STD = torch.tensor([.229, .224, .225])[None, :, None, None]


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _settings(seed=108):
    torch.manual_seed(seed); np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True


def load(kind='batch', device='cuda'):
    """kind='batch': video_depth.VideoDepthAnything; 'stream': video_depth_stream.VideoDepthAnything (official streaming).
    Load frozen weights with strict parameter matching."""
    _settings()
    if kind == 'batch':
        from video_depth_anything.video_depth import VideoDepthAnything
        m = VideoDepthAnything(encoder='vitb', features=128, out_channels=[96, 192, 384, 768], metric=False)
    elif kind == 'stream':
        from video_depth_anything.video_depth_stream import VideoDepthAnything
        m = VideoDepthAnything(encoder='vitb', features=128, out_channels=[96, 192, 384, 768])
    else:
        raise ValueError(kind)
    ck = torch.load(CKPT, map_location='cpu', weights_only=True)
    rep = m.load_state_dict(ck, strict=True)
    assert not rep.missing_keys and not rep.unexpected_keys
    m.eval().requires_grad_(False).to(device)
    assert len(m.head.motion_modules) == 4
    import video_depth_anything.dinov2_layers.attention as da
    import video_depth_anything.motion_module.motion_module as mm
    assert not da.XFORMERS_AVAILABLE and not mm.XFORMERS_AVAILABLE, 'protocol requires the official PyTorch attention (no xformers)'
    m._gs_kind = kind
    return m


def sample_indices(n_frames, mode='ordered', T=32):
    """rint(linspace(0,n-1,32)); static = all first frame; terminal = all last frame."""
    ix = np.rint(np.linspace(0, n_frames - 1, T)).astype('int64')
    if mode == 'static':
        ix[:] = 0
    elif mode == 'terminal':
        ix[:] = n_frames - 1
    else:
        assert mode == 'ordered', mode
    return ix


def prepare(rgb, mask=None, size=384, pad=4, device='cuda'):
    """rgb uint8 (T,H,W,3); mask (T,H,W) or None (None -> target mask = all ones).
    Returns x (1,T,3,size+2pad,size+2pad), m (T,1,..) target mask, v (T,1,..) valid region (0 on padding)."""
    x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(0, 3, 1, 2).float() / 255
    x = F.interpolate(x, (size, size), mode='bilinear', align_corners=False, antialias=True)
    if mask is None:
        m = torch.ones(x.shape[0], 1, size, size)
    else:
        m = F.interpolate(torch.from_numpy(np.ascontiguousarray(mask)).float()[:, None], (size, size), mode='area')
    v = torch.ones_like(m)
    if pad:
        x = F.pad(x, (pad, pad, pad, pad), mode='reflect'); m = F.pad(m, (pad, pad, pad, pad)); v = F.pad(v, (pad, pad, pad, pad))
    x = (x - MEAN) / STD
    assert x.shape[-1] % 14 == 0 and x.shape[-2] % 14 == 0
    return x[None].to(device), m.to(device), v.to(device)


def pool(t, mask, valid):
    """t (T,C,h,w); mask/valid (T,1,H,W). T-generalised version of the Genesis pool() (delta uses the two halves)."""
    t = t.float(); T = t.shape[0]
    w = F.interpolate(mask, t.shape[-2:], mode='area'); v = F.interpolate(valid, t.shape[-2:], mode='area')
    mean = (t * w).sum((0, 2, 3)) / w.sum()
    glob = (t * v).sum((0, 2, 3)) / v.sum()
    out = dict(target=mean, global_=glob)
    if T >= 2 and T % 2 == 0:
        h = T // 2
        out['delta'] = (t[h:] * w[h:]).sum((0, 2, 3)) / w[h:].sum() - (t[:h] * w[:h]).sum((0, 2, 3)) / w[:h].sum()
    return out


@torch.inference_mode()
def forward_tokens(m, x, include_encoder=False, autocast=True):
    """x (1,T,3,H,W) preprocessed. Returns (feats, depth): feats[name] = (T,C,h,w) fp32 (GPU), depth (1,T,H,W).
    Hook positions identical to the Genesis extractor encode(); read-only, the model is not modified."""
    assert m._gs_kind == 'batch'
    feats, hits = {}, []
    def cb(name, temporal=False):
        def hook(module, args, result):
            t = result[0].permute(0, 2, 1, 3, 4).flatten(0, 1) if temporal else result
            feats[name] = t.float()
        return hook
    hs = [m.head.scratch.layer3_rn.register_forward_hook(cb(BRANCHES[0])),
          m.head.scratch.layer4_rn.register_forward_hook(cb(BRANCHES[1])),
          m.head.motion_modules[2].register_forward_hook(cb(BRANCHES[2], True)),
          m.head.motion_modules[3].register_forward_hook(cb(BRANCHES[3], True))]
    hs += [mod.register_forward_hook(lambda module, a, r, i=i: hits.append(i)) for i, mod in enumerate(m.head.motion_modules)]
    orig = m.pretrained.get_intermediate_layers
    if include_encoder:
        ph, pw = x.shape[-2] // 14, x.shape[-1] // 14
        def wrapped(*a, **k):
            out = orig(*a, **k)
            for name, (tok, _cls) in zip(ENC_LAYERS, out):
                feats[name] = tok.float().permute(0, 2, 1).reshape(tok.shape[0], tok.shape[-1], ph, pw)
            return out
        m.pretrained.get_intermediate_layers = wrapped
    try:
        with torch.autocast('cuda', dtype=torch.float16, enabled=autocast):
            depth = m(x)
    finally:
        for h in hs:
            h.remove()
        if include_encoder:
            del m.pretrained.get_intermediate_layers
    assert hits == [0, 1, 2, 3] and all(b in feats for b in BRANCHES)
    return feats, depth


def encode_video(m, rgb, mask, mode='ordered', T=32, size=384, pad=4, include_encoder=False, return_maps=False):
    """Same definition as the Genesis extractor encode(): rgb/mask are all frames of the visible prefix, T frames
    are taken according to mode. Returns result (target/global/delta each (n_layers, 128 or 768), depth_target_mean (T,)),
    ix, shapes[, maps]."""
    ix = sample_indices(len(rgb), mode, T)
    x, w, v = prepare(rgb[ix], mask[ix], size, pad)
    feats, depth = forward_tokens(m, x, include_encoder)
    names = BRANCHES + (ENC_LAYERS if include_encoder else [])
    pooled = {n: pool(feats[n], w, v) for n in names}
    res = {}
    for key in ['target', 'global_', 'delta']:
        res[key.replace('global_', 'global')] = torch.stack([pooled[n][key] for n in BRANCHES]).cpu().numpy()
        if include_encoder:
            res['enc_' + key.replace('global_', 'global')] = torch.stack([pooled[n][key] for n in ENC_LAYERS]).cpu().numpy()
    assert torch.isfinite(depth).all() and (depth >= 0).all()
    res['depth_target_mean'] = ((depth[0, :, None].float() * w).sum((1, 2, 3)) / w.sum((1, 2, 3))).cpu().numpy()
    shapes = {n: list(feats[n].shape) for n in names}
    if return_maps:
        return res, ix, shapes, {n: feats[n].cpu() for n in names}
    return res, ix, shapes


@torch.inference_mode()
def encode_single(m, frames, masks=None, size=384, pad=4, include_encoder=False, repeat_single=False, pooled=True):
    """Single-frame entry: frames uint8 (N,H,W,3), every frame forwarded independently.
    repeat_single=False (default): T=1 forward (the official model accepts any T<=32; temporal attention of length 1).
    repeat_single=True: the frame is repeated 32 times and the 32 outputs are averaged (= the static control).
    pooled=True returns per frame {layer: (C,) target pooling, layer_global: (C,)}; False returns {layer: (C,h,w)} maps (CPU fp32)."""
    out = []
    for i in range(len(frames)):
        rgb = frames[i:i + 1]; mk = None if masks is None else masks[i:i + 1]
        if repeat_single:
            rgb = np.repeat(rgb, 32, 0); mk = None if mk is None else np.repeat(mk, 32, 0)
        x, w, v = prepare(rgb, mk, size, pad)
        feats, _ = forward_tokens(m, x, include_encoder)
        r = {}
        for n, t in feats.items():
            if pooled:
                p = pool(t, w, v)
                r[n] = p['target'].cpu().numpy(); r[n + '_global'] = p['global_'].cpu().numpy()
            else:
                r[n] = t.mean(0).cpu()
        out.append(r)
    return out


def _reset_stream(ms):
    ms.transform = None; ms.frame_id_list = []; ms.frame_cache_list = []; ms.id = -1


def native_depth(frames, mode='batch', model=None, input_size=518, fp32=False, target_fps=-1):
    """frames uint8 (N,H,W,3) RGB. Returns (N,H,W) float32 raw relative depth (official output, disparity-like, unaligned).
    mode: 'batch'   official infer_video_depth (model = load('batch'))
          'stream'  official streaming infer_video_depth_one frame by frame (model = load('stream'), state reset at each call)
          'current' every frame alone: streaming state reset before each frame, official first-frame path (T=1, no context)
          'window'  at most 32 frames in one forward pass (official transform, no overlap alignment; model = load('batch'))
    Preprocessing always uses the official transform (518 short side lower_bound, OpenCV cubic, multiple of 14)."""
    _settings()
    frames = np.asarray(frames)
    if mode == 'batch':
        assert model._gs_kind == 'batch'
        d, _ = model.infer_video_depth(frames, target_fps, input_size=input_size, device='cuda', fp32=fp32)
        return d.astype(np.float32)
    if mode in ('stream', 'current'):
        assert model._gs_kind == 'stream'
        _reset_stream(model); out = []
        for f in frames:
            if mode == 'current':
                _reset_stream(model)
            out.append(model.infer_video_depth_one(f, input_size=input_size, device='cuda', fp32=fp32))
        _reset_stream(model)
        return np.stack(out).astype(np.float32)
    if mode == 'window':
        assert model._gs_kind == 'batch' and len(frames) <= 32
        import cv2
        from torchvision.transforms import Compose
        from video_depth_anything.util.transform import Resize, NormalizeImage, PrepareForNet
        H, W = frames.shape[1:3]
        tf = Compose([Resize(width=input_size, height=input_size, resize_target=False, keep_aspect_ratio=True, ensure_multiple_of=14,
                             resize_method='lower_bound', image_interpolation_method=cv2.INTER_CUBIC),
                      NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), PrepareForNet()])
        x = torch.stack([torch.from_numpy(tf({'image': f.astype(np.float32) / 255.0})['image']) for f in frames])[None].cuda()
        with torch.no_grad(), torch.autocast(device_type='cuda', enabled=not fp32):
            d = model(x)
        d = F.interpolate(d.float().flatten(0, 1)[:, None], size=(H, W), mode='bilinear', align_corners=True)
        return d[:, 0].cpu().numpy().astype(np.float32)
    raise ValueError(mode)
