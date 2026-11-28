"""S2 encoder registry: name -> builder, input variants, layers, notes, conda env."""

from __future__ import annotations
import os

import json
from pathlib import Path

import numpy as np

from touch_probe import s2_common as C

W = C.WORK / "weights"
HF_DINOV2 = Path((os.environ.get("MODEL_ROOT", ".") + "/hf/hub/models--facebook--dinov2-base/snapshots/f9e44c814b77203eaa57a6bdbbd535f21ede1415"))
T3_NORM = W / "t3-large/rct_norm.json"


def _imgnet_variants():
    tf = C.imagenet_tf(224)
    return {"rawrgb": C.v_rawrgb(tf), "bgsub": C.v_bgsub(tf)}


def t3_rct_norm(index=None, n: int = 500, seed: int = 0) -> dict:
    """Official T3 recipe (calculate_normalization.py): per-channel mean/std of raw images /255 over a
    random sample of the dataset; here n=500 RCT frames (seed 0), label-free."""
    if T3_NORM.exists():
        return json.loads(T3_NORM.read_text())
    from touch_probe.preprocess import read_frame_rgb
    index = C.load_index() if index is None else index
    rows = np.random.default_rng(seed).choice(len(index), n, replace=False)
    s, s2, cnt = np.zeros(3), np.zeros(3), 0
    for r in rows:
        a = read_frame_rgb(index.frame_path.iloc[r]).astype(np.float64) / 255.0
        s += a.sum(axis=(0, 1)); s2 += (a ** 2).sum(axis=(0, 1)); cnt += a.shape[0] * a.shape[1]
    mean = s / cnt
    std = np.sqrt(s2 / cnt - mean ** 2)
    d = {"mean": [round(float(x), 5) for x in mean], "std": [round(float(x), 5) for x in std],
         "n": n, "seed": seed, "rows": sorted(int(r) for r in rows), "accum": "float64"}
    T3_NORM.write_text(json.dumps(d))
    return d


def build(name: str):
    """Returns (model, variants, layer_keys->pool stem mapping fn, meta)."""
    if name == "dinov2-vitb14":
        from touch_probe.encoders_s2_hf import HFImageEncoder
        m = HFImageEncoder("dinov2", str(HF_DINOV2), (3, 6, 9, 12))
        return m, _imgnet_variants(), m.n_blocks
    if name == "mae-vitb16":
        from touch_probe.encoders_s2_hf import HFImageEncoder
        m = HFImageEncoder("mae", str(W / "mae-vitb16"), (3, 6, 9, 12))
        return m, _imgnet_variants(), m.n_blocks
    if name == "ijepa-vith14":
        from touch_probe.encoders_s2_hf import HFImageEncoder
        m = HFImageEncoder("ijepa", str(W / "ijepa-vith14"), (8, 16, 24, 32))
        return m, _imgnet_variants(), m.n_blocks
    if name == "vjepa1-vitl16":
        from touch_probe.encoders_vjepa1 import VJEPA1Encoder
        m = VJEPA1Encoder((6, 12, 18, 24))
        return m, _imgnet_variants(), m.n_blocks
    if name == "unitouch":
        from touch_probe.encoders_unitouch import OFFICIAL_TF, UniTouchEncoder
        return UniTouchEncoder(), {"official": C.v_official_file(OFFICIAL_TF)}, None
    if name == "anytouch":
        from touch_probe.encoders_anytouch import OFFICIAL_TF, AnyTouchEncoder
        return AnyTouchEncoder(), {"official": C.v_official_file(OFFICIAL_TF)}, None
    if name == "t3-large":
        from touch_probe.encoders_t3 import T3Encoder, official_tf
        nm = t3_rct_norm()
        return T3Encoder(), {"official": C.v_official_file(official_tf(nm["mean"], nm["std"]))}, None
    if name == "sparsh-dino-base-rand":
        from touch_probe.encoders_randsparsh import RandSparshEncoder
        return RandSparshEncoder(), {"inmain": C.v_inmain()}, None
    if name == "pixel32gray":
        from touch_probe.encoders_pixel import PixelEncoder
        return PixelEncoder(), {"inmain": C.v_inmain()}, None
    raise KeyError(name)


def stem(name: str, variant: str, key: str, n_blocks: int | None) -> str:
    """File stem: <enc>_<input>_<pool>[_L<k>] (last layer has no _L suffix)."""
    if key.startswith("L") and key[1:].isdigit():
        k = int(key[1:])
        return f"{name}_{variant}_patch_mean" + ("" if k == n_blocks else f"_L{k}")
    return f"{name}_{variant}_{key}"


ENV = {"unitouch": "touch_anytouch", "anytouch": "touch_anytouch"}

NOTES = {
    "dinov2-vitb14": "DINOv2 ViT-B/14 (facebook/dinov2-base, no registers), ImageNet norm 224, 256 patches, layers 3/6/9/12",
    "mae-vitb16": "MAE ViT-B/16 (facebook/vit-mae-base, mask_ratio 0, fixed order), ImageNet norm 224, layers 3/6/9/12",
    "ijepa-vith14": "I-JEPA ViT-H/14 (facebook/ijepa_vith14_1k; only ViT-H released, scale differs), 224, layers 8/16/24/32",
    "vjepa1-vitl16": "V-JEPA 1 ViT-L/16 official (vitl16.pth.tar target_encoder), image repeated 16 frames (official image eval), 1568 tokens, layers 6/12/18/24",
    "unitouch": "UniTouch touch encoder ViT-L/14 (ImageBind-style, chfeng/Touch-LLM last_new.ckpt), official CLIP preprocessing raw frame",
    "anytouch": "AnyTouch ViT-L/14 (CLIP-L DataComp init, Google Drive ckpt), DIGIT sensor token, official Resize224 ImageNet norm raw frame",
    "t3-large": "T3-large DIGIT encoder+trunk (FoundationTactile), pretraining II used material labels; official Resize256/CenterCrop224, RCT pixel norm",
    "sparsh-dino-base-rand": "random-init Sparsh-DINO ViT-B (seed 0), IN-main input",
    "pixel32gray": "pixel baseline: IN-main gray 32x32x2=2048 raw (PCA->768 must be fitted per fold on train materials)",
}
