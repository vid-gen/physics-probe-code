"""Feature extraction: one (model, input) unit -> all layers x pools in one forward pass.

Models (original encoder classes of src/touch_probe, strict loads, fp32 no-TF32, eval/no_grad):
  sparsh-dino-base, sparsh-dino-small  touch_probe.encoders.SparshEncoder
  sparsh-mae-base                      touch_probe.encoders_sparsh_mae.SparshMAEEncoder
  sparsh-ijepa-base                    touch_probe.encoders_sparsh_ijepa.SparshIJEPAEncoder
  sparsh-dinov2-base                   touch_probe.encoders_sparsh_dinov2.SparshDinov2Encoder
  sparsh-vjepa-base                    touch_probe.encoders_sparsh_vjepa.SparshVJEPAEncoder
  tvl-vitb                             touch_probe.encoders_tvl.TVLTactileEncoder
Inputs:
  inmain  (Sparsh image models) [diff(k), diff(k-2)] 6x224x224 = touch_probe.features.InMainDataset
  inmaingbg (sparsh-dino-base only; background audit) = inmain with every background replaced
          by the sensor's global median background WORK/outputs/S3/global_bg/sensor_<s>.png
          (engine_c/s3_global_bg.py).
  inraw   (Sparsh image models) [raw(k)/255, raw(k-2)/255]: rotate_crop(raw RGB) -> Resize 224
          (antialias) -> ToTensor; everything else as inmain (no background subtraction).
  video4  (vjepa) official clip [k, k-2, k-4, k-6] of diff frames, 3x4x320x240 (make_clip)
  video4raw (vjepa) same clip of raw frames (rotate_crop, no background subtraction)
  inofficial / indiff / inofficialrot (tvl) = touch_probe.encoders_tvl.make_inputs
Features (all float32, rows = WORK/outputs/R1/features/index.parquet order):
  Sparsh: layer k in {3,6,9,12} patch_mean = mean over patch tokens of backbone.norm(block_k out)
          (= touch_probe.layer_features definition; L12 also cross-checked against
          forward_features x_norm_patchtokens mean, which is what is saved for L12);
          register (L12 only, if the checkpoint has register tokens) = x_norm_regtokens[:, 0].
  TVL:    layer k patch_mean = fc_norm(mean of patch tokens of block_k out) (timm forward_head
          pre_logits; norm is Identity); L12 saved from forward_head; cls (L12) = token 0;
          head (L12) = head(patch_mean).
Output: WORK/outputs/features/<model>_<input>_<pool>_L<layer>.npy + <model>_<input>_meta.json
        (written atomically, *_meta.json last = done marker).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
for _p in (WORK / "src", WORK / "third_party" / "sparsh", WORK / "third_party" / "tvl",
           WORK / "third_party" / "tvl" / "tvl_enc"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from touch_probe.features import InMainDataset, resolve, set_fp32
from touch_probe.preprocess import read_background_rgb, read_frame_rgb, rotate_crop, to_model_tensor

FEAT_DIR = WORK / "outputs" / "features"
INDEX = WORK / "outputs" / "R1" / "features" / "index.parquet"
CLIP_INDEX = WORK / "outputs" / "R1" / "features" / "vjepa_clip_index.parquet"
LAYERS = (3, 6, 9, 12)
SPARSH_IMG = ("sparsh-dino-base", "sparsh-dino-small", "sparsh-mae-base", "sparsh-ijepa-base",
              "sparsh-dinov2-base")
MODEL_INPUTS = {**{m: ("inmain", "inraw") for m in SPARSH_IMG},
                "sparsh-vjepa-base": ("video4", "video4raw"),
                "tvl-vitb": ("inofficial", "indiff", "inofficialrot")}
MODEL_INPUTS["sparsh-dino-base"] = ("inmain", "inraw", "inmaingbg")
GLOBAL_BG = WORK / "outputs" / "S3" / "global_bg"


def feat_name(model: str, inp: str, pool: str, layer: int) -> str:
    return f"{model}_{inp}_{pool}_L{layer}.npy"


def meta_path(model: str, inp: str) -> Path:
    return FEAT_DIR / f"{model}_{inp}_meta.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


class InRawDataset(Dataset):
    """[raw(k), raw(k-2)] in [0,1], rotate_crop + Resize(224) antialias + ToTensor (no diff)."""

    def __init__(self, index: pd.DataFrame):
        self.fk = index["frame_path"].tolist()
        self.fkm2 = index["km2_frame_path"].tolist()

    def __len__(self):
        return len(self.fk)

    def __getitem__(self, i):
        a = to_model_tensor(rotate_crop(read_frame_rgb(resolve(self.fk[i]))))
        b = to_model_tensor(rotate_crop(read_frame_rgb(resolve(self.fkm2[i]))))
        return torch.cat([a, b], 0), i


class ClipDataset(Dataset):
    def __init__(self, clip_index: pd.DataFrame, raw: bool):
        from touch_probe import encoders_sparsh_vjepa as ev
        self.ev = ev
        self.paths = [clip_index[f"clip_path_{t}"].tolist() for t in range(ev.NUM_FRAMES)]
        self.bg = clip_index["background_path"].tolist()
        self.raw = raw
        self._bg: dict = {}

    def __len__(self):
        return len(self.bg)

    def __getitem__(self, i):
        ev = self.ev
        fps = [resolve(self.paths[t][i]) for t in range(ev.NUM_FRAMES)]
        if self.raw:
            imgs = [ev.to_model_tensor(rotate_crop(read_frame_rgb(p))) for p in fps]
            x = torch.stack(imgs, 0).permute(1, 0, 2, 3).contiguous()
        else:
            bgp = self.bg[i]
            if bgp not in self._bg:
                self._bg[bgp] = read_background_rgb(resolve(bgp))
            x = ev.make_clip(fps, bg=self._bg[bgp])
        return x, i


class TVLDataset(Dataset):
    def __init__(self, index: pd.DataFrame, variant: str):
        from touch_probe import encoders_tvl as et
        self.et = et
        self.fp = index["frame_path"].tolist()
        self.bg = index["background_path"].tolist()
        self.variant = variant
        self._bg: dict = {}

    def __len__(self):
        return len(self.fp)

    def __getitem__(self, i):
        bg = None
        if self.variant == "indiff":
            bgp = self.bg[i]
            if bgp not in self._bg:
                self._bg[bgp] = read_background_rgb(resolve(bgp))
            bg = self._bg[bgp]
        return self.et.make_inputs(resolve(self.fp[i]), bg, (self.variant,))[self.variant], i


def load_model(model: str):
    if model in ("sparsh-dino-base", "sparsh-dino-small"):
        from touch_probe.encoders import SparshEncoder
        enc = SparshEncoder(model)
    elif model == "sparsh-mae-base":
        from touch_probe.encoders_sparsh_mae import SparshMAEEncoder
        enc = SparshMAEEncoder()
    elif model == "sparsh-ijepa-base":
        from touch_probe.encoders_sparsh_ijepa import SparshIJEPAEncoder
        enc = SparshIJEPAEncoder()
    elif model == "sparsh-dinov2-base":
        from touch_probe.encoders_sparsh_dinov2 import SparshDinov2Encoder
        enc = SparshDinov2Encoder(with_masktoken=True)
    elif model == "sparsh-vjepa-base":
        from touch_probe.encoders_sparsh_vjepa import SparshVJEPAEncoder
        enc = SparshVJEPAEncoder()
    elif model == "tvl-vitb":
        from touch_probe.encoders_tvl import TVLTactileEncoder
        enc = TVLTactileEncoder()
    else:
        raise KeyError(model)
    return enc


class Hooked(torch.nn.Module):
    def __init__(self, model: str, enc):
        super().__init__()
        self.model, self.enc = model, enc
        self.is_tvl = model == "tvl-vitb"
        bb = enc.backbone
        self.n_blocks = len(bb.blocks)
        if self.n_blocks != 12:
            raise ValueError(f"{model}: {self.n_blocks} blocks")
        self.n_reg = 1 if self.is_tvl else int(bb.num_register_tokens)
        if self.is_tvl and int(getattr(bb, "num_prefix_tokens", 1)) != 1:
            raise ValueError("tvl prefix tokens != 1")
        self._cache: dict = {}
        self._h = [bb.blocks[k - 1].register_forward_hook(self._hook(k)) for k in LAYERS]

    def _hook(self, k):
        def fn(_m, _i, out):
            self._cache[k] = out
        return fn

    @torch.no_grad()
    def forward(self, x):
        self._cache.clear()
        bb = self.enc.backbone
        out: dict = {}
        if self.is_tvl:
            final = self.enc(x)
            for k in LAYERS:
                h = self._cache[k]
                out[("patch_mean", k)] = bb.fc_norm(h[:, self.n_reg:].mean(1))
            out["l12_hook_vs_final"] = (out[("patch_mean", 12)] - final["patch_mean"]).abs().max()
            out[("patch_mean", 12)] = final["patch_mean"]
            out[("cls", 12)] = final["cls"]
            out[("head", 12)] = final["head"]
        else:
            ff = bb.forward_features(x)
            pm = ff["x_norm_patchtokens"].mean(1)
            for k in LAYERS:
                h = self._cache[k]
                out[("patch_mean", k)] = bb.norm(h)[:, self.n_reg:].mean(1)
            out["l12_hook_vs_final"] = (out[("patch_mean", 12)] - pm).abs().max()
            out[("patch_mean", 12)] = pm
            if self.n_reg > 0:
                out[("register", 12)] = ff["x_norm_regtokens"][:, 0]
        self._cache.clear()
        return out


def make_dataset(model: str, inp: str, index: pd.DataFrame):
    if inp not in MODEL_INPUTS[model]:
        raise ValueError(f"input {inp} not defined for {model}")
    if model in SPARSH_IMG:
        if inp == "inmaingbg":
            gi = index.copy()
            gbg = {s: GLOBAL_BG / f"sensor_{int(s)}.png" for s in gi.sensor.unique()}
            missing = [str(p) for p in gbg.values() if not p.exists()]
            if missing:
                raise FileNotFoundError(f"global backgrounds missing: {missing}")
            gi["background_path"] = [str(gbg[s]) for s in gi.sensor]
            return InMainDataset(gi)
        return InMainDataset(index) if inp == "inmain" else InRawDataset(index)
    if model == "sparsh-vjepa-base":
        clip = pd.read_parquet(CLIP_INDEX)
        if not np.array_equal(clip.frame_id.to_numpy(), index.frame_id.to_numpy()):
            raise ValueError("clip index not aligned with index.parquet")
        return ClipDataset(clip, raw=(inp == "video4raw"))
    return TVLDataset(index, inp)


def run(model: str, inp: str, batch_size: int, num_workers: int, limit: int | None = None,
        out_dir: Path = FEAT_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    mp = out_dir / f"{model}_{inp}_meta.json"
    if mp.exists() and limit is None:
        print(f"skip {model}/{inp}: {mp.name} exists", flush=True)
        return json.loads(mp.read_text())
    set_fp32()
    torch.manual_seed(0)
    index = pd.read_parquet(INDEX)
    n = len(index) if limit is None else limit
    ds = make_dataset(model, inp, index)
    if limit is not None:
        ds = torch.utils.data.Subset(ds, list(range(limit)))
    enc = load_model(model).to("cuda").eval()
    hk = Hooked(model, enc).to("cuda").eval()
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                    pin_memory=True, persistent_workers=False)
    feats: dict = {}
    seen = np.zeros(n, dtype=bool)
    t0, gpu_t, max_hook_diff = time.time(), 0.0, 0.0
    for b, (x, idx) in enumerate(dl):
        x = x.to("cuda", non_blocking=True).float()
        idx = idx.numpy()
        torch.cuda.synchronize()
        ts = time.time()
        out = hk(x)
        torch.cuda.synchronize()
        gpu_t += time.time() - ts
        max_hook_diff = max(max_hook_diff, float(out.pop("l12_hook_vs_final")))
        for key, v in out.items():
            if key not in feats:
                feats[key] = np.full((n, v.shape[1]), np.nan, dtype=np.float32)
            feats[key][idx] = v.float().cpu().numpy()
        seen[idx] = True
        if b % 50 == 0 or b == len(dl) - 1:
            print(f"[{model}/{inp}] batch {b + 1}/{len(dl)} {time.time() - t0:.0f}s", flush=True)
    if not seen.all():
        raise RuntimeError(f"{(~seen).sum()} rows not processed")
    files = {}
    for (pool, k), arr in sorted(feats.items(), key=lambda t: (t[0][0], t[0][1])):
        if not np.isfinite(arr).all():
            raise RuntimeError(f"non-finite {pool} L{k}")
        p = out_dir / feat_name(model, inp, pool, k)
        tmp = p.with_suffix(".tmp.npy")
        np.save(tmp, arr)
        os.replace(tmp, p)
        files[f"{pool}_L{k}"] = {"file": p.name, "shape": list(arr.shape), "sha256": sha256(p)}
    meta = {"model": model, "input": inp, "n_rows": n, "batch_size": batch_size,
            "num_workers": num_workers, "loop_seconds": time.time() - t0, "gpu_seconds": gpu_t,
            "max_abs_L12_hook_minus_final": max_hook_diff,
            "strict_load": {"missing": getattr(enc, "missing_keys", None),
                            "unexpected": getattr(enc, "unexpected_keys", None)},
            "files": files, "torch": torch.__version__,
            "timm": __import__("timm").__version__,
            "device": torch.cuda.get_device_name(0), "precision": "fp32, TF32 off",
            "index": str(INDEX), "time": time.strftime("%F %T")}
    if max_hook_diff > 1e-4:
        raise RuntimeError(f"L12 hook vs final mismatch {max_hook_diff}")
    if limit is None:
        tmp = mp.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta, indent=1))
        os.replace(tmp, mp)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="smoke: first N rows, no meta")
    ap.add_argument("--out-dir", type=Path, default=FEAT_DIR)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    bs = a.batch_size
    while True:
        try:
            m = run(a.model, a.input, bs, a.num_workers, a.limit, a.out_dir)
            break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs <= 1:
                raise
            bs //= 2
            print(f"OOM -> batch {bs}", flush=True)
    print(json.dumps({k: m[k] for k in ("model", "input", "loop_seconds",
                                        "max_abs_L12_hook_minus_final")}), flush=True)


if __name__ == "__main__":
    main()
