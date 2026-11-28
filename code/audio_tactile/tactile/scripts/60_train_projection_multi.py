"""P0 + P1supcon + P1pair for additional touch encoders.

Same frozen protocol as R2 (only the feature matrix differs):
  P0        = scripts/20_eval_p0.item_features (cos of L2-normalised features; seq = mean of the
              5 uniform5 frame features, then L2-normalise), identical to scripts/20 / 31.
  P1supcon, P1pair = touch_probe.projection (build_train_data / train_projection / pair_sims),
              split seed 0, 5 folds, TRAIN_SEED 0, hyper-parameters of projection.py (as in 21).
  test pairs = outputs/R1/pairs/<level>_seed0_fold<k>.parquet (split seed 0 only).
Combos (enc x pool, enc name as used in file names; feature file map below):
  sparsh-mae-base/patch_mean, sparsh-ijepa-base/patch_mean,
  sparsh-dinov2-base/{patch_mean, register}, sparsh-vjepa-base/patch_mean,
  tvl-vitb-inofficial/{patch_mean, cls}, tvl-vitb-indiff/{patch_mean, cls}
Outputs (new files only; the script refuses to write any path listed in
outputs/R5_encoders/pre_existing_sha256.txt or already present on disk):
  outputs/R2/sims/<method>_<enc>_<pool>_<level>_seed0_fold<k>.parquet    (pairs columns + sim)
  outputs/R2/projections/<method>_<enc>_<pool>_seed0_fold<k>.pt           (W at best epoch + meta)
  outputs/R2/projections/<method>_<enc>_<pool>_seed0_fold<k>_curve.csv
  outputs/R5_encoders/p0_multi_meta.json, P1_multi_train_summary.csv, P1_multi_run_meta.json
  outputs/R2/P1_MULTI_DONE   ("<sha256>  <relative path>" of every new sims / .pt / curve file;
                              written only after all combos finished)
No test metric is computed here.

Usage:
  cd <OUTPUT_ROOT>/tactile/work && OMP_NUM_THREADS=8 PYTHONPATH=src:third_party/sparsh \
    python scripts/60_train_projection_multi.py
Debug / reproduction of an existing R2 result (only with --out-root outside outputs/R2):
  ... scripts/60_train_projection_multi.py --encs sparsh-dino-base --pools patch_mean \
      --folds 0 --out-root <scratch>
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import torch

from touch_probe import projection as P

R1 = ROOT / "outputs" / "R1"
R2 = ROOT / "outputs" / "R2"
R5 = ROOT / "outputs" / "R5_encoders"
FEAT_DIR = R1 / "features"
SPLIT_SEED = 0
TRAIN_SEED = 0
LEVELS = ("frame", "seq")
FOLDS = (0, 1, 2, 3, 4)
METHODS = ("P0",) + tuple(P.METHODS)

FEATURE_FILES: dict[str, dict[str, tuple[str, str]]] = {
    "sparsh-mae-base": {
        "patch_mean": ("sparsh-mae-base_inmain_patch_mean.npy",
                       "5f652d20cdd9f8344dba2946d1adfee2b14804285b881f2ef8754abffb2f7dc5")},
    "sparsh-ijepa-base": {
        "patch_mean": ("sparsh-ijepa-base_inmain_patch_mean.npy",
                       "89931bb294821497ff02affdd80df4b314abf8291de7b294361c1ab1ce20326a")},
    "sparsh-dinov2-base": {
        "patch_mean": ("sparsh-dinov2-base_inmain_patch_mean.npy",
                       "a768283aa6c1854ecfb01e320d566ae0998fd65843be155eb126e881a0002ffc"),
        "register": ("sparsh-dinov2-base_inmain_register.npy",
                     "22e6f01cceeed45c64bb39d42a8c64daafbd105647d5941ddf3efb1938a94b5b")},
    "sparsh-vjepa-base": {
        "patch_mean": ("sparsh-vjepa-base_inmain_patch_mean.npy",
                       "8ed9c6f1f5119f5695d5cb45e0189bd58d74280056dcb4bb984a8a3d323ed375")},
    "tvl-vitb-inofficial": {
        "patch_mean": ("tvl-vitb_inofficial_patch_mean.npy",
                       "98faf3e9fd2a847099a86e1a13e30a715a6430216d6cb0622800b3e80c415e18"),
        "cls": ("tvl-vitb_inofficial_cls.npy",
                "26051fe444614371c471e895f66c066e1d2c4849b81a1fd4a5ab4cd2b771e595")},
    "tvl-vitb-indiff": {
        "patch_mean": ("tvl-vitb_indiff_patch_mean.npy",
                       "af31c63239fda5a725b0eac26efaed2e4df2fab05e0f517857dbd51490bcd5f7"),
        "cls": ("tvl-vitb_indiff_cls.npy",
                "a4ac0621fa9f5abf2a668545f7bbfb725ac86bcb2e2c35c84759052d9552e9f6")},
}
REFERENCE_FILES: dict[str, dict[str, tuple[str, str | None]]] = {
    "sparsh-dino-base": {"patch_mean": ("sparsh-dino-base_inmain_patch_mean.npy", None),
                         "register": ("sparsh-dino-base_inmain_register.npy", None)},
    "sparsh-dino-small": {"patch_mean": ("sparsh-dino-small_inmain_patch_mean.npy", None),
                          "register": ("sparsh-dino-small_inmain_register.npy", None)},
}


def combos(encs=None, pools=None) -> list[tuple[str, str]]:
    table = FEATURE_FILES | REFERENCE_FILES
    out = []
    for enc in encs or list(FEATURE_FILES):
        for pool in table[enc]:
            if pools is None or pool in pools:
                out.append((enc, pool))
    return out


def feature_path(enc: str, pool: str) -> Path:
    return FEAT_DIR / (FEATURE_FILES | REFERENCE_FILES)[enc][pool][0]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def load_features(enc: str, pool: str, n_rows: int, verify: bool = True) -> np.ndarray:
    path = feature_path(enc, pool)
    feats = np.load(path)
    if feats.shape[0] != n_rows or feats.dtype != np.float32 or not np.isfinite(feats).all():
        raise ValueError(f"{path.name}: shape {feats.shape} dtype {feats.dtype} / non-finite")
    return feats


def load_script20():
    spec = importlib.util.spec_from_file_location("eval_p0", ROOT / "scripts" / "20_eval_p0.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def p0_sims(x: np.ndarray, lut: dict, pairs: pd.DataFrame) -> pd.DataFrame:
    """Exactly the per-fold computation of scripts/20_eval_p0.py main()."""
    ia = np.fromiter((lut[a] for a in pairs.a_id), dtype=np.int64, count=len(pairs))
    ib = np.fromiter((lut[b] for b in pairs.b_id), dtype=np.int64, count=len(pairs))
    out = pairs.copy()
    out["sim"] = np.einsum("ij,ij->i", x[ia], x[ib]).astype(np.float32)
    return out


class Writer:
    """Refuses to overwrite: target must not exist and must not be a pre-existing R2 file."""

    def __init__(self, out_root: Path) -> None:
        self.out_root = out_root
        self.forbidden: set[str] = set()
        pre = R5 / "pre_existing_sha256.txt"
        if out_root.resolve() == R2.resolve():
            if not pre.exists():
                raise SystemExit(f"{pre} missing: snapshot outputs/R2 before writing")
            self.forbidden = {ln.split(None, 1)[1].strip() for ln in pre.read_text().splitlines()
                              if ln.strip()}
        self.written: list[Path] = []

    def check(self, path: Path) -> Path:
        rel = str(path.resolve().relative_to(ROOT)) if path.resolve().is_relative_to(ROOT) \
            else str(path)
        if rel in self.forbidden:
            raise RuntimeError(f"refusing to overwrite pre-existing file {rel}")
        if path.exists():
            raise RuntimeError(f"refusing to overwrite existing file {path}")
        self.written.append(path)
        return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--encs", nargs="+", default=None)
    ap.add_argument("--pools", nargs="+", default=None)
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--folds", type=int, nargs="+", default=list(FOLDS))
    ap.add_argument("--out-root", type=Path, default=R2, help="debug: alternative output root")
    ap.add_argument("--meta-root", type=Path, default=None,
                    help="where summary/meta go (default outputs/R5_encoders, or out-root "
                         "when out-root is not outputs/R2)")
    args = ap.parse_args()
    to_r2 = args.out_root.resolve() == R2.resolve()
    todo_enc = combos(args.encs, args.pools)
    if to_r2 and any(e in REFERENCE_FILES for e, _ in todo_enc):
        raise SystemExit("existing R2 encoders only allowed with --out-root outside outputs/R2")
    full_run = (to_r2 and args.encs is None and args.pools is None
                and list(args.methods) == list(METHODS) and list(args.folds) == list(FOLDS))
    meta_root = args.meta_root or (R5 if to_r2 else args.out_root)
    t_all = time.time()
    proj_dir, sims_dir = args.out_root / "projections", args.out_root / "sims"
    for d in (proj_dir, sims_dir, meta_root):
        d.mkdir(parents=True, exist_ok=True)
    w = Writer(args.out_root)
    manifest = pd.read_parquet(R1 / "manifest.parquet")
    index = pd.read_parquet(FEAT_DIR / "index.parquet")
    split = pd.read_parquet(R1 / "splits" / f"mat5fold_seed{SPLIT_SEED}.parquet")
    pairs = {(lv, k): pd.read_parquet(R1 / "pairs" / f"{lv}_seed{SPLIT_SEED}_fold{k}.parquet")
             for lv in LEVELS for k in args.folds}
    s20 = load_script20()
    torch.set_num_threads(8)

    for enc, pool in todo_enc:
        for method in args.methods:
            for k in args.folds:
                for lv in LEVELS:
                    p = sims_dir / f"{method}_{enc}_{pool}_{lv}_seed{SPLIT_SEED}_fold{k}.parquet"
                    Writer.check(w, p)
                if method != "P0":
                    stem = f"{method}_{enc}_{pool}_seed{SPLIT_SEED}_fold{k}"
                    Writer.check(w, proj_dir / f"{stem}.pt")
                    Writer.check(w, proj_dir / f"{stem}_curve.csv")
    w.written.clear()

    p0_rows, summary = [], []
    n_total = len(todo_enc) * len([m for m in args.methods if m != "P0"]) * len(args.folds)
    i_p1 = 0
    for enc, pool in todo_enc:
        t_feat = time.time()
        feats = load_features(enc, pool, len(index))
        fpath = feature_path(enc, pool)
        fsha = sha256(fpath)
        print(f"== {enc}/{pool}: {fpath.name} {feats.shape} ({time.time() - t_feat:.1f}s)",
              flush=True)
        if "P0" in args.methods:
            for lv in LEVELS:
                x, lut = s20.item_features(feats, index, lv)
                for k in args.folds:
                    out = p0_sims(x, lut, pairs[(lv, k)])
                    assert len(out) == len(pairs[(lv, k)])
                    name = f"P0_{enc}_{pool}_{lv}_seed{SPLIT_SEED}_fold{k}.parquet"
                    out.to_parquet(w.check(sims_dir / name), index=False)
                    sim = out.sim.to_numpy()
                    p0_rows.append({"file": name, "rows": len(out),
                                    "sim_mean_pos": float(sim[out.label == 1].mean()),
                                    "sim_mean_neg": float(sim[out.label == 0].mean())})
            print(f"   P0: {2 * len(args.folds)} sims files", flush=True)
        for method in [m for m in args.methods if m != "P0"]:
            for k in args.folds:
                i_p1 += 1
                t0 = time.time()
                roles = P.split_roles(split, k)
                data = P.build_train_data(feats, index, manifest, roles, SPLIT_SEED, k)
                assert not data.used_materials & set(roles["test"]), \
                    "training touched test materials"
                res = P.train_projection(data, method, TRAIN_SEED, SPLIT_SEED, k,
                                         device=args.device)
                t_train = time.time() - t0
                name = f"{method}_{enc}_{pool}_seed{SPLIT_SEED}_fold{k}"
                torch.save({
                    "weight": res.weight, "method": method, "encoder": enc, "pool": pool,
                    "split_seed": SPLIT_SEED, "train_seed": TRAIN_SEED, "fold": k,
                    "best_epoch": res.best_epoch, "best_val_auroc": res.best_val_auroc,
                    "n_batches_per_epoch": res.n_batches_per_epoch,
                    "hyper": {"proj_dim": P.PROJ_DIM, "tau": P.TAU, "margin": P.MARGIN,
                              "lr": P.LR, "weight_decay": P.WEIGHT_DECAY,
                              "max_epochs": P.MAX_EPOCHS, "n_mat": P.N_MAT_PER_BATCH,
                              "n_seq": P.N_SEQ_PER_MAT, "input_l2norm": True},
                    "features": str(fpath.relative_to(ROOT)), "features_sha256": fsha,
                    "train_materials": roles["train"], "val_materials": roles["val"],
                }, w.check(proj_dir / f"{name}.pt"))
                res.curve.to_csv(w.check(proj_dir / f"{name}_curve.csv"), index=False)
                n_pairs = {}
                for lv in LEVELS:
                    pr = pairs[(lv, k)]
                    assert set(pr.a_id.str.split("/").str[0]) \
                        | set(pr.b_id.str.split("/").str[0]) <= set(roles["test"])
                    sims = P.pair_sims(res.weight, feats, index, pr, lv)
                    assert len(sims) == len(pr)
                    sims.to_parquet(w.check(sims_dir / f"{method}_{enc}_{pool}_{lv}_seed"
                                                       f"{SPLIT_SEED}_fold{k}.parquet"),
                                    index=False)
                    n_pairs[lv] = len(sims)
                row = {"method": method, "encoder": enc, "pool": pool,
                       "features": fpath.name, "feat_dim": feats.shape[1],
                       "split_seed": SPLIT_SEED, "fold": k, "train_seed": TRAIN_SEED,
                       "n_train_materials": len(roles["train"]),
                       "n_val_materials": len(roles["val"]), "n_train_seqs": data.n_train_seqs,
                       "n_train_frames": len(data.feats_train),
                       "n_batches_per_epoch": res.n_batches_per_epoch,
                       "n_val_pairs": len(data.val_labels),
                       "n_val_pos": int(data.val_labels.sum()),
                       "val_auroc_epoch0": float(res.curve.val_auroc.iloc[0]),
                       "best_epoch": res.best_epoch, "best_val_auroc": res.best_val_auroc,
                       "last_val_auroc": float(res.curve.val_auroc.iloc[-1]),
                       "n_frame_pairs": n_pairs["frame"], "n_seq_pairs": n_pairs["seq"],
                       "train_seconds": round(t_train, 2),
                       "total_seconds": round(time.time() - t0, 2)}
                summary.append(row)
                pd.DataFrame(summary).to_csv(meta_root / "P1_multi_train_summary.csv",
                                             index=False)
                print(f"[{i_p1}/{n_total}] {name}: best_epoch={res.best_epoch} "
                      f"val_auroc={res.best_val_auroc:.4f} "
                      f"(ep0 {row['val_auroc_epoch0']:.4f}) {row['total_seconds']:.1f}s",
                      flush=True)
    total = time.time() - t_all
    (meta_root / "p0_multi_meta.json").write_text(json.dumps({
        "n_files": len(p0_rows), "files": p0_rows,
        "definition": "scripts/20_eval_p0.item_features: cos of L2-normalised features; seq = "
                      "mean of uniform5 frame features then L2-normalise; float64 compute, "
                      "float32 stored"}, indent=1))
    (meta_root / "P1_multi_run_meta.json").write_text(json.dumps({
        "total_seconds": total, "device": args.device, "n_p1_combos": len(summary),
        "combos": [f"{e}/{p}" for e, p in todo_enc], "methods": list(args.methods),
        "folds": list(args.folds), "torch": torch.__version__,
        "features": {f"{e}/{p}": str(feature_path(e, p).relative_to(ROOT))
                     for e, p in todo_enc}}, indent=2))
    print(f"all done in {total:.1f}s ({len(w.written)} new files)", flush=True)
    if full_run:
        done = R2 / "P1_MULTI_DONE"
        if done.exists():
            raise RuntimeError(f"{done} exists")
        lines = [f"{sha256(f)}  {f.relative_to(ROOT)}" for f in sorted(w.written)]
        done.write_text("\n".join(lines) + "\n")
        print(f"wrote {done} ({len(lines)} files)")


if __name__ == "__main__":
    main()
