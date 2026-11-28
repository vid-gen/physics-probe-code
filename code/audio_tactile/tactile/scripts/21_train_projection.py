"""R2-D: train the P1 linear projections (P1supcon, P1pair) and write test-pair similarities.

Combos: {P1supcon, P1pair} x {sparsh-dino-base, sparsh-dino-small} x {patch_mean, register}
        x 5 folds of split seed 0, plus {P1supcon, P1pair} x sparsh-dino-base x patch_mean
        x 5 folds of split seeds 1 and 2 (their test pairs are rebuilt here with the
        scripts/04_make_pairs.py rule and RNG; not written to outputs/R1).
Outputs:
  outputs/R2/projections/<method>_<enc>_<pool>_seed<s>_fold<k>.pt         (W at best epoch + meta)
  outputs/R2/projections/<method>_<enc>_<pool>_seed<s>_fold<k>_curve.csv  (per-epoch loss / val AUROC)
  outputs/R2/projections/P1_train_summary.csv
  outputs/R2/sims/<method>_<enc>_<pool>_<level>_seed<s>_fold<k>.parquet   (pairs columns + sim)
  outputs/R2/P1_DONE  (sims file list + sha256; written only after every combo finished)
No test metric is computed here.

Usage: PYTHONPATH=src python scripts/21_train_projection.py
"""

from __future__ import annotations

import argparse
import hashlib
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
ENCODERS = ("sparsh-dino-base", "sparsh-dino-small")
POOLS = ("patch_mean", "register")
TRAIN_SEED = 0
LEVELS = ("frame", "seq")


def combos() -> list[tuple[str, str, str, int, int]]:
    out = [(m, e, p, 0, k) for m in P.METHODS for e in ENCODERS for p in POOLS for k in range(5)]
    out += [(m, "sparsh-dino-base", "patch_mean", s, k)
            for s in (1, 2) for m in P.METHODS for k in range(5)]
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=None, help="debug: run only the first N combos")
    ap.add_argument("--no-done", action="store_true", help="do not write outputs/R2/P1_DONE")
    ap.add_argument("--out-root", type=Path, default=R2, help="debug: alternative output root")
    args = ap.parse_args()
    t_all = time.time()
    out_root = args.out_root
    proj_dir, sims_dir = out_root / "projections", out_root / "sims"
    proj_dir.mkdir(parents=True, exist_ok=True)
    sims_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_parquet(R1 / "manifest.parquet")
    index = pd.read_parquet(R1 / "features" / "index.parquet")
    splits = {s: pd.read_parquet(R1 / "splits" / f"mat5fold_seed{s}.parquet") for s in (0, 1, 2)}
    feats_cache: dict[tuple[str, str], np.ndarray] = {}
    todo = combos()[: args.limit]
    summary, sims_files = [], []
    for i, (method, enc, pool, s, k) in enumerate(todo):
        t0 = time.time()
        if (enc, pool) not in feats_cache:
            feats_cache[(enc, pool)] = np.load(R1 / "features" / f"{enc}_inmain_{pool}.npy")
        feats = feats_cache[(enc, pool)]
        roles = P.split_roles(splits[s], k)
        data = P.build_train_data(feats, index, manifest, roles, s, k)
        assert not data.used_materials & set(roles["test"]), "training touched test materials"
        res = P.train_projection(data, method, TRAIN_SEED, s, k, device=args.device)
        t_train = time.time() - t0
        name = f"{method}_{enc}_{pool}_seed{s}_fold{k}"
        torch.save({
            "weight": res.weight, "method": method, "encoder": enc, "pool": pool,
            "split_seed": s, "train_seed": TRAIN_SEED, "fold": k,
            "best_epoch": res.best_epoch, "best_val_auroc": res.best_val_auroc,
            "n_batches_per_epoch": res.n_batches_per_epoch,
            "hyper": {"proj_dim": P.PROJ_DIM, "tau": P.TAU, "margin": P.MARGIN, "lr": P.LR,
                      "weight_decay": P.WEIGHT_DECAY, "max_epochs": P.MAX_EPOCHS,
                      "n_mat": P.N_MAT_PER_BATCH, "n_seq": P.N_SEQ_PER_MAT,
                      "input_l2norm": True},
            "train_materials": roles["train"], "val_materials": roles["val"],
        }, proj_dir / f"{name}.pt")
        res.curve.to_csv(proj_dir / f"{name}_curve.csv", index=False)
        n_pairs = {}
        for level in LEVELS:
            if s == 0:
                pairs = pd.read_parquet(R1 / "pairs" / f"{level}_seed0_fold{k}.parquet")
            else:
                pairs = P.make_test_pairs(manifest, roles["test"], s, k, level)
            assert set(pairs.a_id.str.split("/").str[0]) | set(pairs.b_id.str.split("/").str[0]) \
                <= set(roles["test"])
            sims = P.pair_sims(res.weight, feats, index, pairs, level)
            assert len(sims) == len(pairs)
            out = sims_dir / f"{method}_{enc}_{pool}_{level}_seed{s}_fold{k}.parquet"
            sims.to_parquet(out, index=False)
            sims_files.append(out)
            n_pairs[level] = len(sims)
        row = {"method": method, "encoder": enc, "pool": pool, "split_seed": s, "fold": k,
               "train_seed": TRAIN_SEED, "n_train_materials": len(roles["train"]),
               "n_val_materials": len(roles["val"]), "n_train_seqs": data.n_train_seqs,
               "n_train_frames": len(data.feats_train),
               "n_batches_per_epoch": res.n_batches_per_epoch,
               "n_val_pairs": len(data.val_labels), "n_val_pos": int(data.val_labels.sum()),
               "val_auroc_epoch0": float(res.curve.val_auroc.iloc[0]),
               "best_epoch": res.best_epoch, "best_val_auroc": res.best_val_auroc,
               "last_val_auroc": float(res.curve.val_auroc.iloc[-1]),
               "n_frame_pairs": n_pairs["frame"], "n_seq_pairs": n_pairs["seq"],
               "train_seconds": round(t_train, 2), "total_seconds": round(time.time() - t0, 2)}
        summary.append(row)
        pd.DataFrame(summary).to_csv(proj_dir / "P1_train_summary.csv", index=False)
        print(f"[{i + 1}/{len(todo)}] {name}: best_epoch={res.best_epoch} "
              f"val_auroc={res.best_val_auroc:.4f} (ep0 {row['val_auroc_epoch0']:.4f}) "
              f"{row['total_seconds']:.1f}s", flush=True)
    total = time.time() - t_all
    print(f"all done in {total:.1f}s", flush=True)
    meta = {"total_seconds": total, "device": args.device, "n_combos": len(todo),
            "torch": torch.__version__}
    (proj_dir / "P1_run_meta.json").write_text(json.dumps(meta, indent=2))
    if not args.no_done and args.limit is None:
        lines = [f"{sha256(f)}  {f.relative_to(ROOT)}" for f in sorted(sims_files)]
        (out_root / "P1_DONE").write_text("\n".join(lines) + "\n")
        print(f"wrote {out_root / 'P1_DONE'} ({len(lines)} files)")


if __name__ == "__main__":
    main()
