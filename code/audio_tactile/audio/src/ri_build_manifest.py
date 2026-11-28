#!/usr/bin/env python
"""ri_build_manifest.py -- RealImpact probe pipeline, step 2.1: object quality table, labels and clip manifest.

Outputs (only new files are written unless --overwrite):
  data/realimpact_quality.csv            quality table of 50 objects (row mic 7 / angle 0 / distance 0)
  data/material_labels_realimpact_v2.csv 50 objects; columns name, material_v2, in_material_exp, in_distance_exp (+ helper columns)
  data/manifest_realimpact_full.csv      34 objects x 600 rows = 20,400 rows

Quality metrics (raw 48 kHz npy values, no resampling):
  onset          = first sample with |x| >= 0.10 * max|x|
  rms_onset100ms = RMS(x[onset : onset + 4800])            (first 100 ms after the onset)
  rms_tail1s     = RMS(x[-48000:])                          (last 1 s of the recording)
  energy_ratio_db = 20*log10(rms_onset100ms / rms_tail1s);  keep = energy_ratio_db >= 40
  spectral_flatness_2s = geometric / arithmetic mean of the Welch power spectrum of the first 2 s
                          (96000 samples; nperseg=4096, hann, 50% overlap; DC removed)
  helper column energy_ratio_db_tail1to2s: tail taken as x[48000:96000] (sensitivity reference, not used for keep)
The keep set must equal the predefined list of 34 objects, otherwise the script stops.

Manifest row order: objects by ascending object_id, inside an object hit0_row 0..599; clips_*.npy / emb_*.npy are row-aligned.
  peak_raw   = max|x[:96000]| (raw 48 kHz values)
  rms_raw_db = 20*log10(RMS(x[:96000])) (raw values, not dBFS)
"""
import argparse, os, sys
import numpy as np
import pandas as pd
from scipy.signal import welch

ROOT = (os.environ.get("OUTPUT_ROOT", ".") + "/audio_encoder")
HIT0 = (os.environ.get("DATA_ROOT", ".") + "/RealImpact/hit0")
LABELS = os.path.join(ROOT, "data/material_labels_realimpact.csv")
OUT_Q = os.path.join(ROOT, "data/realimpact_quality.csv")
OUT_L = os.path.join(ROOT, "data/material_labels_realimpact_v2.csv")
OUT_M = os.path.join(ROOT, "data/manifest_realimpact_full.csv")
SR = 48000
N_WIN = 2 * SR
N_ROWS = 600
THR_DB = 40.0

EXCLUDED_16 = {27, 28, 31, 32, 33, 34, 68, 81, 83, 35, 36, 73, 97, 100, 67, 19}
LOWCONF_6 = {6, 51, 59, 60, 22, 96}
MATERIAL_V2_MAP = {"Steel": "Metal", "Iron": "Metal"}
EXPECTED_MAT_COUNTS = {"Ceramic": 14, "Metal": 8, "Plastic": 4, "Glass": 2}
EXPECTED_METAL = {37, 86, 89, 90, 91, 92, 17, 43}
EXPECTED_PLASTIC = {23, 48, 49, 50}
EXPECTED_GLASS = {93, 94}


def meta(name):
    m = os.path.join(HIT0, f"{name}_meta")
    return (np.load(f"{m}/angle.npy")[:N_ROWS], np.load(f"{m}/distance.npy")[:N_ROWS],
            np.load(f"{m}/micID.npy")[:N_ROWS])


def rms(y):
    return float(np.sqrt(np.mean(np.asarray(y, np.float64) ** 2)))


def quality_row(name):
    a, d, mi = meta(name)
    idx = np.flatnonzero((a == 0) & (d == 0) & (mi == 7))
    if len(idx) != 1:
        raise RuntimeError(f"{name}: angle0/dist0/mic7 rows = {idx.tolist()}")
    i = int(idx[0])
    x = np.asarray(np.load(os.path.join(HIT0, f"{name}_hit0.npy"), mmap_mode="r")[i], dtype=np.float64)
    pk = float(np.abs(x).max())
    on = int(np.argmax(np.abs(x) >= 0.10 * pk))
    r_on = rms(x[on:on + int(0.1 * SR)])
    r_tail = rms(x[-SR:])
    r_tail12 = rms(x[SR:2 * SR])
    f, P = welch(x[:N_WIN], fs=SR, nperseg=4096, window="hann", noverlap=2048)
    P = P[1:]
    P = np.maximum(P, 1e-300)
    flat = float(np.exp(np.mean(np.log(P))) / np.mean(P))
    return dict(hit0_row=i, n_samples=len(x), onset_sample=on, onset_ms=1000.0 * on / SR,
                peak_abs=pk, rms_onset100ms=r_on, rms_tail1s=r_tail,
                energy_ratio_db=20 * np.log10(r_on / r_tail),
                energy_ratio_db_tail1to2s=20 * np.log10(r_on / r_tail12),
                spectral_flatness_2s=flat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    for p in (OUT_Q, OUT_L, OUT_M):
        if os.path.exists(p) and not args.overwrite:
            sys.exit(f"refuse to overwrite existing {p}")

    lab = pd.read_csv(LABELS).sort_values("object_id").reset_index(drop=True)
    assert len(lab) == 50

    q = []
    for _, r in lab.iterrows():
        d = quality_row(r["name"])
        q.append(dict(object_id=int(r.object_id), name=r["name"], material=r.material,
                      confidence=r.confidence, **d))
    q = pd.DataFrame(q)
    q["keep"] = (q.energy_ratio_db >= THR_DB).astype(int)
    keep_set = set(q.object_id[q.keep == 1])
    expected_keep = set(lab.object_id) - EXCLUDED_16
    if keep_set != expected_keep:
        print(f"[DEVIATION] computed keep set != the predefined 34. extra={sorted(keep_set - expected_keep)} "
              f"missing={sorted(expected_keep - keep_set)}")
        q.to_csv(os.path.join(ROOT, "outputs/ri/realimpact_quality_MISMATCH.csv"), index=False)
        sys.exit(2)
    print(f"keep set OK: {len(keep_set)} objects == the predefined list")
    q.to_csv(OUT_Q, index=False, float_format="%.6g")

    L = lab[["object_id", "name", "material", "confidence"]].rename(columns={"material": "material_orig"}).copy()
    L["material_v2"] = L.material_orig.map(lambda m: MATERIAL_V2_MAP.get(m, m))
    L["in_distance_exp"] = (~L.object_id.isin(EXCLUDED_16)).astype(int)
    L["in_material_exp"] = ((L.in_distance_exp == 1) & (~L.object_id.isin(LOWCONF_6))).astype(int)
    L = L[["name", "material_v2", "in_material_exp", "in_distance_exp", "object_id", "material_orig", "confidence"]]
    mat = L[L.in_material_exp == 1]
    cnt = mat.material_v2.value_counts().to_dict()
    assert len(mat) == 28 and cnt == EXPECTED_MAT_COUNTS, cnt
    assert set(mat.object_id[mat.material_v2 == "Metal"]) == EXPECTED_METAL
    assert set(mat.object_id[mat.material_v2 == "Plastic"]) == EXPECTED_PLASTIC
    assert set(mat.object_id[mat.material_v2 == "Glass"]) == EXPECTED_GLASS
    assert L.in_distance_exp.sum() == 34
    L.to_csv(OUT_L, index=False)
    print("labels v2:", cnt, "distance objs:", int(L.in_distance_exp.sum()))

    rows = []
    for _, r in L[L.in_distance_exp == 1].sort_values("object_id").iterrows():
        name = r["name"]
        a, d, mi = meta(name)
        trip = set(zip(a.tolist(), d.tolist(), mi.tolist()))
        assert len(trip) == N_ROWS, f"{name}: duplicate (angle,distance,mic)"
        X = np.load(os.path.join(HIT0, f"{name}_hit0.npy"), mmap_mode="r")
        assert X.shape[0] == N_ROWS and X.shape[1] >= N_WIN, X.shape
        W = np.asarray(X[:, :N_WIN], dtype=np.float64)
        pk = np.abs(W).max(1)
        rr = np.sqrt(np.mean(W ** 2, 1))
        for i in range(N_ROWS):
            rows.append(dict(clip_id=f"{name}__a{a[i]:03d}_d{d[i]}_m{mi[i]:02d}", name=name,
                             material_v2=r.material_v2, in_material_exp=int(r.in_material_exp),
                             hit0_row=i, angle=int(a[i]), distance_mm=int(d[i]), mic=int(mi[i]),
                             peak_raw=float(pk[i]), rms_raw_db=float(20 * np.log10(rr[i]))))
    M = pd.DataFrame(rows)
    assert len(M) == 20400 and M.clip_id.is_unique
    M.to_csv(OUT_M, index=False, float_format="%.8g")
    print(f"manifest rows={len(M)} objects={M.name.nunique()} in_material_exp rows={int(M.in_material_exp.sum())}")


if __name__ == "__main__":
    main()
