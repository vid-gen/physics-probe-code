"""ABO mass136 MLP-head readout on v2_fair feature stores (mlp_vs_ridge_mass and controls).

Runs the frozen v1 MLP-head protocol (mass_probe.experiments.abo_mass_mlp_head.run_abo_mlp_head, = scripts/48:
2-hidden-layer MLP, grid h{256,1024} x p{0,0.3} x wd{1e-4,1e-2} x seeds{0,1,2}, val-MAE selection per fold,
in-domain + 49-fold LOCO, linear-head control, MSE appendix) unchanged.  The only change: its v1 FeatureStore is
replaced in-process by a thin shim over the v2_fair store (readout.stores.MassStore, rep target_mask) for one key.

usage: python mass_mlp_v2f.py --model ltx25_22b [--key L29_s0.420] [--features-root T/features] [--out-root ...]
Default key = the ridge-selected key in <ridge-root>/mass136/<model>/selected.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("DATA_ROOT", ""))
C = Path(os.environ.get("PROBE_REPO", ""))
T = Path(os.environ.get("OUTPUT_ROOT", "")) / "paper_runs_20261105"
sys.path.insert(0, str(C / "src"))
os.environ.setdefault("MASS_PROBE_ROOT", str(ROOT))

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--key", default=None)
    ap.add_argument("--features-root", default=str(T / "features"))
    ap.add_argument("--ridge-root", default=str(T / "results/single_image_v2f"))
    ap.add_argument("--out-root", default=str(T / "results/single_image_mass_mlp"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-mse", action="store_true")
    ap.add_argument("--fold-shard", default=None, help="i/n: compute only folds[i::n] into out/shards/s<i>/folds; "
                    "the last shard to finish links all fold caches into out/folds and assembles the full result")
    args = ap.parse_args()

    from mass_probe.v2_fair.readout.stores import MassStore
    import mass_probe.experiments.abo_mass_mlp_head as M

    model_dir = Path(args.features_root) / "mass136" / args.model
    key = args.key
    if key is None:
        sel = json.loads((Path(args.ridge_root) / "mass136" / args.model / "selected.json").read_text())
        key = sel["selected_key"]
    ms = MassStore.open(args.model, model_dir)
    if key not in ms.keys:
        raise SystemExit(f"key {key} not in {ms.keys}")

    class _V2Shim:
        def __init__(self, path):
            self.path = Path(path)
            self.layer_names = [key]
            self.representations = [ms.representation]

        def check_alignment(self):
            return {"ok": True, "note": "v2_fair MassStore (row_id aligned by MassStore.load)"}

        def load(self, layer, rep, row_ids):
            assert layer == key and rep == ms.representation
            return ms.load(key, np.asarray(row_ids, dtype=np.int64))

    M.FeatureStore = _V2Shim
    if args.device.startswith("cuda"):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    cfg = M.AboMlpHeadConfig(model=args.model, store_path=str(model_dir), layer=key, device=args.device,
                             data_root=str(ROOT / "data/ABO_derived/mass136_dataset"),
                             run_linear=True, run_mse_appendix=not args.no_mse, smoke=args.smoke,
                             smoke_loco_folds=int(os.environ.get("A_SMOKE_LOCO", "0")))
    out = Path(args.out_root).resolve() / f"{args.model}__{key}"
    if args.fold_shard:
        i, n = (int(v) for v in args.fold_shard.split("/"))
        orig = M._build_folds

        def _sub(valid, c):
            f, hv = orig(valid, c)
            return f[i::n], hv

        M._build_folds = _sub
        sh = out / "shards" / f"s{i}"
        M.run_abo_mlp_head(cfg, root=C, out_dir=str(sh))
        (sh / "SHARD_DONE").write_text("ok")
        M._build_folds = orig
        done = [out / "shards" / f"s{j}" / "SHARD_DONE" for j in range(n)]
        if not all(d.exists() for d in done):
            print(f"[shard {i}/{n}] done; waiting for other shards", flush=True)
            return 0
        try:
            fd = os.open(str(out / ".assemble.lock"), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
        except FileExistsError:
            print("[shard] another shard assembles", flush=True)
            return 0
        (out / "folds").mkdir(parents=True, exist_ok=True)
        for j in range(n):
            for pk in (out / "shards" / f"s{j}" / "folds").glob("*.pkl"):
                dst = out / "folds" / pk.name
                if not dst.exists():
                    os.symlink(pk, dst)
    summary = M.run_abo_mlp_head(cfg, root=C, out_dir=str(out))
    pooled = {(r["variant"], r["protocol"]): r for r in summary["pooled"]}
    res = {"model": args.model, "key": key, "store": str(model_dir), "out": str(out),
           "mlp_best_in_domain_mae_log2": pooled.get(("mlp_best", "in_domain_test"), {}).get("mae_log2"),
           "mlp_best_loco_mae_log2": pooled.get(("mlp_best", "loco"), {}).get("mae_log2"),
           "linear_best_in_domain_mae_log2": pooled.get(("linear_best", "in_domain_test"), {}).get("mae_log2"),
           "linear_best_loco_mae_log2": pooled.get(("linear_best", "loco"), {}).get("mae_log2"),
           "elapsed_sec": summary.get("elapsed_sec")}
    (out / "a_summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
