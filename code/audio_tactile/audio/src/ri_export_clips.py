#!/usr/bin/env python
"""ri_export_clips.py -- RealImpact probe pipeline, step 2.2: export the 2-s encoder input clips.

For every row of data/manifest_realimpact_full.csv take the first 96000 samples (2 s at 48 kHz) of the matching hit0.npy row,
scipy.signal.resample_poly(x, up=1, down=3) (float64, default Kaiser window) -> 32000 samples at 16 kHz.
  outputs/ri/clips_raw.npy  (20400, 32000) float32 = y * g_all, g_all = 0.95 / max_all |y| (one constant for all 20400 clips, after resampling)
  outputs/ri/clips_norm.npy (20400, 32000) float32 = y * 0.95 / max|y_i| (per clip peak normalisation)
  outputs/ri/clips_meta.json: g_all, row of the largest peak, etc.
"""
import os, sys, json, time
import numpy as np
import pandas as pd
from scipy.signal import resample_poly

ROOT = (os.environ.get("OUTPUT_ROOT", ".") + "/audio_encoder")
HIT0 = (os.environ.get("DATA_ROOT", ".") + "/RealImpact/hit0")
MAN = os.path.join(ROOT, "data/manifest_realimpact_full.csv")
OUT = os.path.join(ROOT, "outputs/ri")
N_WIN, N16 = 96000, 32000
TARGET = 0.95


def resample_rows(X48):
    return resample_poly(np.asarray(X48, dtype=np.float64), 1, 3, axis=1)


def main():
    t0 = time.time()
    M = pd.read_csv(MAN)
    n = len(M)
    for p in ("clips_raw.npy", "clips_norm.npy"):
        if os.path.exists(os.path.join(OUT, p)):
            sys.exit(f"refuse to overwrite {p}")
    Y = np.zeros((n, N16), dtype=np.float64)
    for name, g in M.groupby("name", sort=False):
        rows = g.index.values
        X = np.load(os.path.join(HIT0, f"{name}_hit0.npy"), mmap_mode="r")
        y = resample_rows(X[g.hit0_row.values, :N_WIN])
        assert y.shape == (len(g), N16), y.shape
        Y[rows] = y
        print(f"{name}: {len(g)} rows", flush=True)
    peaks = np.abs(Y).max(1)
    assert (peaks > 0).all()
    imax = int(np.argmax(peaks))
    g_all = TARGET / float(peaks[imax])
    raw = (Y * g_all).astype(np.float32)
    norm = (Y * (TARGET / peaks)[:, None]).astype(np.float32)
    np.save(os.path.join(OUT, "clips_raw.npy"), raw)
    np.save(os.path.join(OUT, "clips_norm.npy"), norm)
    pr = np.abs(raw).max(1); pn = np.abs(norm).max(1)
    meta = dict(g_all=g_all, g_all_db=20 * np.log10(g_all), max_peak_16k_raw_units=float(peaks[imax]),
                max_peak_row=imax, max_peak_clip_id=M.clip_id[imax],
                raw_max_peak=float(pr.max()), raw_min_peak=float(pr.min()),
                raw_peak_dbfs_min=float(20 * np.log10(pr.min())),
                norm_peak_min=float(pn.min()), norm_peak_max=float(pn.max()),
                nan_raw=int(np.isnan(raw).sum()), nan_norm=int(np.isnan(norm).sum()),
                shape=list(raw.shape), dtype="float32",
                resampler="scipy.signal.resample_poly(x_float64, 1, 3) default window",
                seconds=time.time() - t0)
    json.dump(meta, open(os.path.join(OUT, "clips_meta.json"), "w"), indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
