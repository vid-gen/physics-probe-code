"""Parameterised ABO spins read-out (v1 ``scripts/81_run_abo_spins_readout.py`` without its hard-coding).

v1 81 fixed ``MODEL = "wan21_1p3b"``, ``POSITIONS = (L6..L30)``, ``SINGLE_FRAME_DIR`` (wan mass136 board) and parsed
``sigma = int(layer.rpartition("_t")[2])`` (ValueError for image-model layer names such as ``L24``).  Here the model,
positions, single-frame reference and key parsing are arguments; everything else (split, LOCO >= 10 folds,
in520 subset, ridge, alpha grid, selection rule, fingerprint, output layout) is the v1 code: the per-key fit is the
unchanged library :func:`mass_probe.experiments.abo_spins_readout.run_spins_key`, the ranking is
``rank_val_selection`` and the frame join is ``build_readout_frame``.  The loop below is a line-by-line copy of
v1 81 ``main`` with the four hard-coded names replaced.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mass_probe.experiments.abo_spins_readout import (
    SpinsReadoutConfig,
    build_readout_frame,
    heldout_categories,
    paired_rows_metrics,
    rank_val_selection,
    rep_label,
    run_spins_key,
)
from mass_probe.features.feature_store import FeatureStore

from .io import md5_file

_T_RE = re.compile(r"^(?P<pos>.+)_t(?P<t>\d+)$")
_S_RE = re.compile(r"^(?P<pos>.+)_s(?P<s>\d+\.\d+)$")
_POS_NUM = re.compile(r"(\d+)")


def parse_key(layer: str) -> tuple[int, float]:
    """``<pos>_t<1000 sigma>`` (v1) or ``<pos>_s<sigma:.3f>`` (v2 common.key_name) -> ``(t = round(1000 sigma), sigma)``;
    a key without a noise suffix (noise-free image encoder) -> ``(0, nan)``.

    ``t`` only orders ties in :func:`rank_val_selection` (smaller t first); for image models all t are 0 and the
    tie-break falls through to the position order, as in v1.
    """
    ms = _S_RE.match(layer)
    if ms is not None:
        sig = float(ms.group("s"))
        return round(1000 * sig), sig
    m = _T_RE.match(layer)
    if m is None:
        return 0, float("nan")
    t = int(m.group("t"))
    return t, t / 1000.0


def natural_positions(names: list[str]) -> list[str]:
    """Order position directories by their first integer (L6 < L12 < ...); names without digits last, alphabetical."""
    def k(n: str):
        m = _POS_NUM.search(n)
        return (0, int(m.group(1)), n) if m else (1, 0, n)
    return sorted(names, key=k)


def discover_positions(features_root: Path, reps: list[str]) -> list[str]:
    """Position sub-stores present under any ``<features_root>/<rep>/``; order from store metadata if recorded."""
    found: set[str] = set()
    declared: list[str] | None = None
    for rep in reps:
        d = features_root / rep
        if not d.is_dir():
            continue
        for p in d.iterdir():
            if (p / "store_metadata.json").is_file():
                found.add(p.name)
                if declared is None:
                    md = json.loads((p / "store_metadata.json").read_text(encoding="utf-8"))
                    if isinstance(md.get("positions"), list):
                        declared = [str(x) for x in md["positions"]]
    if declared and set(found) <= set(declared):
        return [p for p in declared if p in found]
    return natural_positions(sorted(found))


def _md5(path: Path) -> str:
    return md5_file(path)


def _pooled_dict(pooled: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {r["protocol"]: r for r in pooled}


def single_frame_reference(base: Path, sf_dir: str | None, sf_key: str | None = None) -> dict[str, Any]:
    """v1 81 ``single_frame_reference`` with the directory as an argument (None -> no reference).

    ``sf_key`` (added later) overrides ``selected.json`` -- v1 image-encoder boards have no selected.json (fixed last
    layer, e.g. ``results/abo_backbone_comparison/siglip2_base_512/L12_target_mask``)."""
    if not sf_dir:
        return {}
    root = Path(sf_dir) if Path(sf_dir).is_absolute() else base / sf_dir
    if sf_key:
        sel = {"selected_key": sf_key}
    else:
        sel_path = root / "selected.json"
        if not sel_path.is_file():
            return {}
        sel = json.loads(sel_path.read_text(encoding="utf-8"))
    pred = root / f"{sel['selected_key']}_target_mask" / "predictions_per_image.parquet"
    if not pred.is_file():
        pred = root / "keys" / str(sel["selected_key"]) / "predictions_per_image.parquet"
    if not pred.is_file():
        return {}
    try:
        rel = str(pred.relative_to(base))
    except ValueError:
        rel = str(pred)
    return {"key": sel["selected_key"], "table": pd.read_parquet(pred), "path": rel}


@dataclass
class ReadoutArgs:
    model: str
    features_root: Path
    manifest: Path
    out_root: Path
    subset: str = "all"
    reps: list[str] = field(default_factory=lambda: ["ctrl1", "ctrl2A"])
    poolings: list[str] = field(default_factory=lambda: ["target_mask"])
    positions: list[str] | None = None
    data_root: str = str(Path(os.environ.get("DATA_ROOT", "")) / "data/abo_spins")
    single_frame_dir: str | None = None
    sf_key: str | None = None
    sf_tag: str = "wan21"
    min_heldout: int = 10
    force: bool = False
    reference_spins: list[str] | None = None
    repo: Path = Path(".")


def run_key(store: FeatureStore, frame: pd.DataFrame, layer: str, pooling: str, out_dir: Path,
            fingerprint: dict[str, Any], cfg: SpinsReadoutConfig, force: bool, model: str,
            data_root: str) -> dict[str, Any]:
    """v1 81 ``run_key`` with ``model`` / ``data_root`` as arguments."""
    rs = out_dir / "run_summary.json"
    if rs.is_file() and not force:
        old = json.loads(rs.read_text(encoding="utf-8"))
        if old.get("fingerprint") == fingerprint and (out_dir / "predictions_per_image.parquet").is_file():
            old["_reused"] = True
            return old
    X = store.load(layer, pooling, frame["store_row_id"].to_numpy(np.int64))
    res = run_spins_key(X, frame, model, layer, pooling, data_root, cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    res["table"].to_parquet(out_dir / "predictions_per_image.parquet", index=False)
    pd.DataFrame(res["pooled"]).to_csv(out_dir / "metrics_pooled.csv", index=False)
    res["per_category"].to_csv(out_dir / "metrics_per_category.csv", index=False)
    summary = {
        "model": model, "store_path": str(store.path), "layer": layer,
        "representation": pooling, "n_rows": len(res["table"]),
        "n_in_domain": int((res["table"]["protocol"] == "in_domain_test").sum()),
        "n_loco": int((res["table"]["protocol"] == "loco").sum()),
        "in_domain_val_mae_log2": res["in_domain_val_mae_log2"], "in_domain_alpha": res["in_domain_alpha"],
        "n_train": res["n_train"], "n_val": res["n_val"], "n_test": res["n_test"],
        "fold_alphas": res["fold_alphas"], "skipped_folds": res["skipped"], "pooled": res["pooled"],
        "feature_shape": list(X.shape), "out_dir": str(out_dir), "fingerprint": fingerprint,
    }
    tmp = rs.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    os.replace(tmp, rs)
    summary["_reused"] = False
    return summary


def run_readout(a: ReadoutArgs, log=print) -> pd.DataFrame:
    """v1 81 ``main`` body, parameterised.  Returns the summary frame (also written to ``summary_<subset>.csv``)."""
    REPO = a.repo
    if os.environ.get("MASS_PROBE_DEVICE", "cpu") == "cpu":
        log("[e_s_readout] WARNING: MASS_PROBE_DEVICE not set -> sklearn CPU ridge (protocol requires cuda)")
    feat_root = a.features_root
    out_root = a.out_root / a.subset
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_parquet(a.manifest)
    man_md5 = _md5(a.manifest)
    cfg = SpinsReadoutConfig(min_heldout_class_size=a.min_heldout)
    positions = a.positions or discover_positions(feat_root, a.reps)
    mr_path = feat_root / "merge_report.json"
    merge_md5 = _md5(mr_path) if mr_path.is_file() else None
    t0 = time.time()
    summary_rows: list[dict[str, Any]] = []
    sf = single_frame_reference(REPO, a.single_frame_dir, a.sf_key) if a.subset == "in520" else {}
    n_keys = n_reused = 0
    tag = a.sf_tag

    def rel(p: str) -> str:
        return str(Path(p).relative_to(REPO)) if str(p).startswith(str(REPO)) else p

    for rep in a.reps:
        rows_by_label: dict[str, list[dict[str, Any]]] = {}
        frames_by_label: dict[str, pd.DataFrame] = {}
        for pos_order, pos in enumerate(positions):
            spath = feat_root / rep / pos
            if not (spath / "store_metadata.json").is_file():
                log(f"[e_s_readout] skip missing store {spath}")
                continue
            store = FeatureStore(spath)
            al = store.check_alignment()
            if not al["ok"]:
                raise RuntimeError(f"alignment failed {spath}: {al}")
            frame = build_readout_frame(manifest, store.index, a.subset)
            if a.reference_spins is not None and a.subset == "all":
                got = sorted(frame["spin_id"].astype(str))
                if got != sorted(a.reference_spins):
                    raise RuntimeError(f"{spath}: spin set differs from the reference ({len(got)} vs "
                                       f"{len(a.reference_spins)})")
            n_store = len(store.index)
            row_hash = hashlib.md5(frame["store_row_id"].to_numpy(np.int64).tobytes()).hexdigest()
            for pooling in a.poolings:
                if pooling not in store.representations:
                    continue
                label = rep_label(rep, pooling)
                frames_by_label[label] = frame
                for layer in store.layer_names:
                    fp = {"manifest_md5": man_md5, "subset": a.subset, "store": str(spath), "n_store_rows": n_store,
                          "row_hash": row_hash, "min_heldout": cfg.min_heldout_class_size,
                          "alphas": list(cfg.alphas), "bucket_max": cfg.heldout_train_bucket_max,
                          "merge_report_md5": merge_md5}
                    out_dir = out_root / label / f"{layer}_{pooling}"
                    s = run_key(store, frame, layer, pooling, out_dir, fp, cfg, a.force, a.model, a.data_root)
                    n_keys += 1
                    n_reused += int(s["_reused"])
                    pooled = _pooled_dict(s["pooled"])
                    t, sigma = parse_key(layer)
                    rows_by_label.setdefault(label, []).append({
                        "model": a.model, "subset": a.subset, "representation": rep, "pooling": pooling,
                        "label": label, "key": layer, "position": pos, "pos_order": pos_order, "t": t,
                        "sigma": sigma,
                        "in_domain_val_mae_log2": s["in_domain_val_mae_log2"], "in_domain_alpha": s["in_domain_alpha"],
                        "n_train": s["n_train"], "n_val": s["n_val"], "n_test": s["n_test"],
                        "in_domain_test_mae_log2": pooled["in_domain_test"]["mae_log2"],
                        "loco_mae_log2": pooled["loco"]["mae_log2"],
                        "out_dir": rel(str(s["out_dir"])),
                    })
                    log(f"[e_s_readout] {a.model} {a.subset} {label} {layer}: val={s['in_domain_val_mae_log2']:.4f} "
                        f"in_dom={pooled['in_domain_test']['mae_log2']:.4f} loco={pooled['loco']['mae_log2']:.4f} "
                        f"{'(reused) ' if s['_reused'] else ''}({time.time() - t0:.0f}s)")

        for label, rows in rows_by_label.items():
            sel = rank_val_selection(pd.DataFrame(rows))
            ldir = out_root / label
            sel.to_csv(ldir / "val_selection.csv", index=False)
            best = sel.iloc[0]
            kdir = REPO / best["out_dir"] if not Path(best["out_dir"]).is_absolute() else Path(best["out_dir"])
            table = pd.read_parquet(kdir / "predictions_per_image.parquet")
            table.to_parquet(ldir / "predictions_per_image.parquet", index=False)
            table.to_csv(ldir / "predictions_per_image.csv", index=False)
            shutil.copyfile(kdir / "metrics_pooled.csv", ldir / "metrics_pooled.csv")
            shutil.copyfile(kdir / "metrics_per_category.csv", ldir / "metrics_per_category.csv")
            pooled = pd.read_csv(kdir / "metrics_pooled.csv").set_index("protocol")
            ksum = json.loads((kdir / "run_summary.json").read_text(encoding="utf-8"))
            frame = frames_by_label[label]
            held = heldout_categories(frame, cfg.min_heldout_class_size)
            sigma_best = float(best["sigma"])
            selected = {
                "model": a.model, "subset": a.subset, "label": label, "representation": best["representation"],
                "pooling": best["pooling"], "selected_key": best["key"], "position": best["position"],
                "t": int(best["t"]), "sigma": None if math.isnan(sigma_best) else sigma_best,
                "criterion": "argmin in-domain validation MAE_log2 (ridge train->val, alpha on val); test not consulted;"
                             " ties -> smaller sigma, earlier position",
                "in_domain_val_mae_log2": float(best["in_domain_val_mae_log2"]),
                "store_path": str(feat_root / best["representation"] / best["position"]),
                "key_dir": best["out_dir"], "n_keys_ranked": len(sel), "candidate_keys": sel["key"].tolist(),
                "loco_min_heldout": cfg.min_heldout_class_size, "loco_heldout_categories": list(held),
                "skipped_folds": ksum.get("skipped_folds", []), "manifest": str(a.manifest), "manifest_md5": man_md5,
                "protocol_version": "v2_fair",
            }
            (ldir / "selected.json").write_text(json.dumps(selected, indent=2, default=float), encoding="utf-8")

            def g(proto: str, col: str, pooled: pd.DataFrame = pooled) -> float:
                return float(pooled.loc[proto, col]) if proto in pooled.index and col in pooled.columns else float("nan")

            row = {
                "model": a.model,
                "subset": a.subset, "label": label, "representation": best["representation"],
                "pooling": best["pooling"], "selected_key": best["key"], "position": best["position"],
                "sigma": sigma_best, "alpha_in_domain": float(best["in_domain_alpha"]),
                "n_rows": len(frame), "n_train": int(best["n_train"]), "n_val": int(best["n_val"]),
                "n_test": int(best["n_test"]), "n_loco": int(np.nan_to_num(g("loco", "n"))),
                "n_loco_folds": len(held),
                "val_mae_log2": float(best["in_domain_val_mae_log2"]),
                "in_domain_mae_log2": g("in_domain_test", "mae_log2"),
                "in_domain_within2x": g("in_domain_test", "within2x"),
                "in_domain_spearman": g("in_domain_test", "spearman"),
                "in_domain_const_mae_log2": g("in_domain_test", "const_mae_log2"),
                "loco_mae_log2": g("loco", "mae_log2"), "loco_within2x": g("loco", "within2x"),
                "loco_spearman": g("loco", "spearman"), "loco_const_mae_log2": g("loco", "const_mae_log2"),
            }
            if a.subset == "in520":
                items_in = table.loc[table["protocol"] == "in_domain_test", "item_id"].astype(str).tolist()
                items_lo = table.loc[table["protocol"] == "loco", "item_id"].astype(str).tolist()
                if sf:
                    row[f"sf_{tag}_key"] = sf["key"]
                    for proto, items, ptag in (("in_domain_test", items_in, "in_domain"), ("loco", items_lo, "loco")):
                        ref = paired_rows_metrics(sf["table"], proto, items)
                        ref_items = sf["table"].loc[sf["table"]["protocol"] == proto, "item_id"].astype(str).tolist()
                        own = paired_rows_metrics(table, proto, ref_items)
                        row[f"sf_{tag}_{ptag}_n_matched"] = ref["n"]
                        row[f"sf_{tag}_{ptag}_mae_log2"] = ref["mae_log2"]
                        row[f"sf_{tag}_{ptag}_within2x"] = ref["within2x"]
                        row[f"sf_{tag}_{ptag}_spearman"] = ref["spearman"]
                        row[f"spins_{ptag}_mae_log2_on_sf_matched"] = own["mae_log2"]
                        row[f"spins_{ptag}_n_on_sf_matched"] = own["n"]
                all_sel = a.out_root / "all" / label / "predictions_per_image.parquet"
                if all_sel.is_file():
                    full = pd.read_parquet(all_sel)
                    in520_items = frame["item_id"].astype(str).tolist()
                    for proto, ptag in (("in_domain_test", "in_domain"), ("loco", "loco")):
                        m = paired_rows_metrics(full, proto, in520_items)
                        row[f"fullset_model_{ptag}_n_in520"] = m["n"]
                        row[f"fullset_model_{ptag}_mae_log2_in520"] = m["mae_log2"]
            summary_rows.append(row)
            log(f"[e_s_readout][select] {a.model} {a.subset} {label}: {best['key']} "
                f"val={best['in_domain_val_mae_log2']:.4f} in_dom={row['in_domain_mae_log2']:.4f} "
                f"loco={row['loco_mae_log2']:.4f}")

    summ = pd.DataFrame(summary_rows)
    summ_path = a.out_root / f"summary_{a.subset}.csv"
    summ.to_csv(summ_path, index=False)
    done = {"model": a.model, "subset": a.subset, "features_root": str(feat_root), "manifest": str(a.manifest),
            "manifest_md5": man_md5, "positions": positions, "reps": a.reps, "poolings": a.poolings,
            "n_keys": n_keys, "n_reused": n_reused, "labels": [r["label"] for r in summary_rows],
            "summary_csv": str(summ_path), "seconds": round(time.time() - t0, 1), "merge_report_md5": merge_md5,
            "single_frame_reference": sf.get("path") if sf else None, "protocol_version": "v2_fair"}
    (out_root / "readout_done.json").write_text(json.dumps(done, indent=2), encoding="utf-8")
    log(f"[e_s_readout] DONE {a.model} subset={a.subset} keys={n_keys} reused={n_reused} labels={len(summary_rows)} "
        f"-> {summ_path} ({time.time() - t0:.0f}s)")
    return summ
