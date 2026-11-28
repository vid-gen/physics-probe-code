"""Split the all-layer dual store produced by extract_fb.py --fallback max_cover (meanpool = [original rule | fallback rule], 2C columns)
into standard v2_fair stores:
  <feat>/fbmax_all/paco_material/<m>/<key>/  all layers, fallback rule (layer-wise probing + material MLP on all layers)
  <feat>/fbmax4/...    4 candidate layers (unified evaluation: layer chosen on validation among 4) -- features.npz/index.parquet are
                       symlinks into fbmax_all, the meta candidate layers are set back to the 4
  <feat>/fbmaxlast/... last layer only (cosine / logistic regression / LDA of the "last layer" table) -- symlinks, meta candidate layers = [last]
  <feat>/orig4/...     4 candidate layers, original rule (old valid-subset reproduction + "at least 4 hard cells" sensitivity,
                       rule without fallback), separate files
Fallback rule: instances with >=1 hard cell (coverage >=0.5) are bitwise equal to the original rule; instances with 0 hard cells but some
coverage use the cell(s) with the highest coverage (ties averaged) and get valid=True, and index.parquet gains used_fallback;
instances with zero coverage / load failure stay valid=False and are listed in zero_cover_rows.csv for review.
Checks: on rows with hard cells both halves of the dual store are bitwise equal; per-layer statistics columns agree; otherwise exit with an error.
usage: python split_dual.py --feat <features/<m>> --model <m> --cand L10,L20,L30,L40 [--delete-dual]
"""
import argparse, json, os, shutil, time
from pathlib import Path
import numpy as np, pandas as pd

TASK = "paco_material"


def atomic_savez(p: Path, arrays):
    tmp = p.with_name(p.name + f".tmp{os.getpid()}.npz"); np.savez(tmp, **arrays); os.replace(tmp, p)


def atomic_text(p: Path, s: str):
    tmp = p.with_name(p.name + f".tmp{os.getpid()}"); tmp.write_text(s); os.replace(tmp, p)


def restrict_meta(meta, keys, note):
    mm = json.loads(json.dumps(meta))
    mm["candidate_keys"] = list(keys); mm["candidate_positions"] = list(keys)
    if isinstance(mm.get("spec"), dict):
        mm["spec"]["positions"] = list(keys)
    mm["videoenc_store"] = note
    return mm


def write_store(dst: Path, arrays, idx, meta):
    dst.mkdir(parents=True, exist_ok=True)
    meta = dict(meta); meta["reps"] = {k: list(v.shape[1:]) for k, v in arrays.items() if getattr(v, "ndim", 0) == 2}
    atomic_savez(dst / "features.npz", arrays); idx.to_parquet(dst / "index.parquet", index=False)
    atomic_text(dst / "meta.json", json.dumps(meta, indent=1, sort_keys=True, default=str))
    atomic_text(dst / "DONE", time.strftime("%Y-%m-%d %H:%M:%S") + "\n")


def link_store(dst: Path, src: Path, meta):
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("features.npz", "index.parquet"):
        if (dst / f).is_symlink() or (dst / f).exists():
            (dst / f).unlink()
        os.symlink(src / f, dst / f)
    atomic_text(dst / "meta.json", json.dumps(meta, indent=1, sort_keys=True, default=str))
    atomic_text(dst / "DONE", time.strftime("%Y-%m-%d %H:%M:%S") + "\n")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--feat", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--cand", required=True); ap.add_argument("--delete-dual", action="store_true"); a = ap.parse_args()
    feat, m, cand = Path(a.feat), a.model, a.cand.split(",")
    dual = feat / "dual" / TASK / m
    keys = sorted((p.name for p in dual.iterdir() if (p / "DONE").is_file()), key=lambda k: int(k[1:]))
    if not all(k in keys for k in cand):
        raise SystemExit(f"candidate keys {cand} missing in {keys}")
    last = keys[-1]
    rep = {"model": m, "keys": keys, "candidate_keys": cand, "last_key": last, "per_key": {}}
    ref = None
    for k in keys:
        src = dual / k
        dst_all = feat / "fbmax_all" / TASK / m / k
        meta = json.loads((src / "meta.json").read_text())
        z = dict(np.load(src / "features.npz", allow_pickle=False)); idx = pd.read_parquet(src / "index.parquet")
        mp = z["meanpool"]; n, c2 = mp.shape
        if c2 % 2:
            raise SystemExit(f"{src}: meanpool width {c2} not even")
        c = c2 // 2; orig, fb = mp[:, :c], mp[:, c:]
        nh, osum, valid = z["n_hard"], z["occ_sum"], z["valid"].astype(bool)
        hard = nh >= 1
        if not np.array_equal(orig[hard].view(np.uint32), fb[hard].view(np.uint32)):
            raise SystemExit(f"{src}: fallback half differs from orig half on rows with >=1 hard cell")
        if np.any(valid & ~hard):
            raise SystemExit(f"{src}: valid rows with n_hard==0")
        st = (nh, osum, valid)
        if ref is None:
            ref = st
        elif not all(np.array_equal(x, y) for x, y in zip(st, ref)):
            raise SystemExit(f"{src}: row stats differ between keys")
        used_fb = (nh == 0) & (osum > 0); zero = (nh == 0) & (osum == 0)
        note_fb = {"variant": "fbmax", "from_dual": str(src), "n_used_fallback": int(used_fb.sum()), "n_zero_cover_or_load_fail": int(zero.sum()),
                   "rule": "rows with >=1 hard (occ>=0.5) cell: bitwise = frozen rule; rows with 0 hard cells and some coverage: mean of the "
                           "max-coverage cell(s), valid=True, used_fallback=True; zero coverage / load failure: unchanged, valid=False"}
        if not (dst_all / "DONE").is_file():
            zz = dict(z); zz["meanpool"] = np.ascontiguousarray(np.where(hard[:, None], orig, fb)); zz["valid"] = valid | used_fb
            ii = idx.copy(); ii["valid"] = zz["valid"]; ii["used_fallback"] = used_fb
            mm = dict(meta); mm["n_valid"] = int(zz["valid"].sum()); mm["videoenc_store"] = dict(note_fb, layers="all")
            write_store(dst_all, zz, ii, mm)
        meta_all = json.loads((dst_all / "meta.json").read_text())
        if k in cand:
            d4 = feat / "orig4" / TASK / m / k
            if not (d4 / "DONE").is_file():
                zz = dict(z); zz["meanpool"] = np.ascontiguousarray(orig)
                write_store(d4, zz, idx, restrict_meta(meta, cand, {"variant": "orig", "from_dual": str(src),
                                                                    "rule": "frozen v2_fair material pooling (unchanged); 4 candidate layers"}))
            link_store(feat / "fbmax4" / TASK / m / k, dst_all, restrict_meta(meta_all, cand, dict(note_fb, layers="4 candidate layers")))
        if k == last:
            link_store(feat / "fbmaxlast" / TASK / m / k, dst_all, restrict_meta(meta_all, [last], dict(note_fb, layers="last layer only")))
        rep["per_key"][k] = {"dim": c, "n_rows": int(n), "n_used_fallback": int(used_fb.sum()), "n_nan": int(np.isnan(mp).sum()),
                             "n_inf": int(np.isinf(mp).sum())}
        del z, mp, orig, fb
    nh, osum, valid = ref
    idx = pd.read_parquet(dual / keys[0] / "index.parquet")
    cols = [x for x in ("feature_row", "sample_id", "image_id", "ann_id", "is_part", "material") if x in idx.columns]
    used_fb = (nh == 0) & (osum > 0); zero = (nh == 0) & (osum == 0)
    df = idx[cols].copy(); df["n_hard"] = nh; df["occ_sum"] = osum
    df[used_fb].to_csv(feat / "fallback_rows.csv", index=False); df[zero].to_csv(feat / "zero_cover_rows.csv", index=False)
    rep.update({"n_used_fallback": int(used_fb.sum()), "n_zero_cover_or_load_fail": int(zero.sum()), "n_own_invalid_orig": int((~valid).sum()),
                "n_nan_total": int(sum(v["n_nan"] for v in rep["per_key"].values())), "n_inf_total": int(sum(v["n_inf"] for v in rep["per_key"].values())),
                "finished": time.strftime("%F %T")})
    atomic_text(feat / "split_report.json", json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "per_key"}, indent=1))
    if rep["n_nan_total"] or rep["n_inf_total"]:
        raise SystemExit("NaN/inf in features")
    if a.delete_dual:
        shutil.rmtree(feat / "dual"); print("deleted", feat / "dual")


if __name__ == "__main__":
    main()
