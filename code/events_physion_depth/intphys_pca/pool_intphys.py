#!/usr/bin/env python3
"""Pool the IntPhys2 Main (1012 clips) v3 features of one model row into a small, permanent npz .

Per clip and per stored (layer, sigma) slice of feat_global (spatial mean per time step, shape T' x D):
  mean  = time mean of the per-time-step feature
  delta = time mean of |f_t - f_{t-1}| per channel
(identical to viz_intphys2_earlier.py:load, computed in float64).
Output (NOT under features/, never deleted):
  OUTPUT_ROOT/intphys2_pca_features/<row>/pooled_all_layers.npz
     mean, delta : float16 (N, n_layers, n_sigmas, D)    (D trimmed to the largest real layer width; zero padding of
                   narrower layers kept and documented by layer_dims)
     clip_id, layer_names, sigma_names, layer_dims
     figure_layer_pooled.npz : float32 mean / delta of the figure slice (layer / sigma of the previous figures)
  and writes POOL_OK (marker for the feature clean-up task).
usage: pool_intphys.py --row <row>
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

import os
OUTPUT_ROOT = Path(os.environ.get("OUTPUT_ROOT", "./outputs"))
REL = Path(__file__).resolve().parents[3]
FEAT = OUTPUT_ROOT / "features/intphys2"
OUT = OUTPUT_ROOT / "intphys2_pca_features"
MANIFEST = REL / "manifests/events_physion_depth/intphys/intphys_manifest_v1.csv"
LAYERS_USED = REL / "readouts/events_physion_depth/intphys/layers_used.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--row", required=True)
    a = ap.parse_args()
    t0 = time.time()
    rows = [r for r in csv.DictReader(open(MANIFEST, newline="")) if r["dataset"] == "intphys2" and r["subset"] == "Main"]
    clips = [r["clip_id"] for r in rows]
    assert len(clips) == 1012, len(clips)
    d = FEAT / a.row / "main"
    missing = [c for c in clips if not (d / f"{c}.npz").is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} clips missing, e.g. {missing[:3]}")
    meta0 = None
    xm = xd = None
    for i, c in enumerate(clips):
        with np.load(d / f"{c}.npz", allow_pickle=False) as z:
            g = z["feat_global"].astype(np.float64)
            meta = json.loads(str(z["meta_json"]))
        if meta0 is None:
            meta0 = meta
            L, S, Tp, D = g.shape
            xm = np.zeros((len(clips), L, S, D), np.float32)
            xd = np.zeros((len(clips), L, S, D), np.float32)
        assert meta["layers"] == meta0["layers"] and meta["sigmas"] == meta0["sigmas"], c
        xm[i] = g.mean(2)
        xd[i] = np.abs(np.diff(g, axis=2)).mean(2)
        if i % 200 == 0:
            print(f"[pool] {a.row} {i}/{len(clips)} {time.time() - t0:.0f}s", flush=True)
    od = OUT / a.row
    od.mkdir(parents=True, exist_ok=True)
    ld = meta0.get("layer_dims") or {}
    layer_dims = np.array([int(ld.get(l, xm.shape[-1])) for l in meta0["layers"]])
    tmp = od / "pooled_all_layers.tmp.npz"
    np.savez(tmp, mean=xm.astype(np.float16), delta=xd.astype(np.float16), clip_id=np.array(clips),
             layer_names=np.array(meta0["layers"]), sigma_names=np.array(meta0["sigmas"]), layer_dims=layer_dims,
             time_steps=np.array(int(meta0.get("T_prime", meta0.get("T'", -1)))))
    tmp.rename(od / "pooled_all_layers.npz")
    lu = {r["model"]: r for r in csv.DictReader(open(LAYERS_USED, newline=""))}[a.row]
    li, si = meta0["layers"].index(lu["layer_name"]), meta0["sigmas"].index(lu["sigma_name"])
    dim = int(layer_dims[li])
    np.savez(od / "figure_layer_pooled.npz", mean=xm[:, li, si, :dim], delta=xd[:, li, si, :dim], clip_id=np.array(clips),
             layer_name=np.array(lu["layer_name"]), sigma_name=np.array(lu["sigma_name"]), layer_index=np.array(li),
             sigma_index=np.array(si))
    info = dict(row=a.row, figure_layer=lu["layer_name"], figure_sigma=lu["sigma_name"], n_clips=len(clips), shape=list(xm.shape), layers=meta0["layers"], sigmas=meta0["sigmas"],
                layer_dims=layer_dims.tolist(), time_steps=meta0.get("T_prime", meta0.get("T'")),
                protocol_hash=meta0.get("protocol_hash"), seconds=round(time.time() - t0, 1))
    (od / "pool_info.json").write_text(json.dumps(info, indent=1))
    (od / "POOL_OK").write_text(time.strftime("%F %T"))
    print("[pool] done", json.dumps(info)[:400], flush=True)


if __name__ == "__main__":
    main()
