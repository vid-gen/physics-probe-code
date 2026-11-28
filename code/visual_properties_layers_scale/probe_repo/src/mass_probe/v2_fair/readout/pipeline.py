"""Per-model readout runs: scan all candidate keys -> unified key selection -> full readout of the selected key;
idempotent and resumable (one jsonl line per key, a DONE marker per model).

Result layout (results/v2_fair/ or a provisional subdirectory):
  mass136/<model>/candidates_partial.jsonl   one line per candidate key (val metrics + report-only test/LOCO)
  mass136/<model>/keys/<key>/{predictions_per_image.parquet, metrics_pooled.csv, run_summary.json}
  mass136/<model>/{candidates.csv, selected.json, model_info.json, DONE}
  material/<ds>/<model>/candidates_partial.jsonl, metrics_R3_allkeys.csv
  material/<ds>/<model>/{candidates.csv, selected.json, metrics.csv, hyperparams.csv, predictions.parquet,
                         summary.json, model_info.json, DONE}
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from . import material as MT
from .config import PROTOCOL_VERSION, S2_FOLDS_ALL, S2_UU_FOLDS, SPLITS
from .mass import READOUT_CONFIG, MassContext, run_mass_key, write_mass_key
from .select import rank_mass, rank_material, write_selected
from .stores import MassStore, MaterialStore


def _jsonl_read(p: Path) -> List[Dict[str, Any]]:
    if not p.is_file():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _jsonl_append(p: Path, rec: Dict[str, Any]) -> None:
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=float, ensure_ascii=False) + "\n")


def _model_info(model: str, task: str, meta: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    keep = ("family", "input_side", "precision", "params_M", "approx_params_m", "geometry", "noise_grid",
            "protocol_version", "candidate_keys", "weights", "env", "ranked", "display_name", "note",
            "sample_ids_sha256", "smoke_limit", "sigma_grid", "ranked_by_task", "exclude_from_invalid_union",
            "role_by_task", "validity_position", "grid_shapes", "valid_rule_er", "min_hard")
    info = {"model": model, "task": task, **{k: meta[k] for k in keep if k in meta}, **extra}
    return info


def run_mass_model(model: str, model_dir: Path, out_root: Path, ctx: MassContext, *, device: str = "cuda",
                   loco_all_keys: bool = True, emit: Callable[[str], None] = print, force: bool = False) -> Dict:
    out = out_root / "mass136" / model
    if (out / "DONE").is_file() and not force:
        emit(f"[mass {model}] already done, skipping")
        return json.loads((out / "selected.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    st = MassStore.open(model, model_dir)
    vid = ctx.valid["row_id"].to_numpy(np.int64)
    if not np.array_equal(np.sort(st.row_ids), np.sort(vid)):
        raise RuntimeError(f"[mass {model}] store row_id set differs from manifest valid ({len(st.row_ids)} vs {len(vid)})")
    part = out / "candidates_partial.jsonl"
    done = {r["key"] for r in _jsonl_read(part)}
    t0 = time.time()
    for key in st.keys:
        if key in done:
            continue
        X = st.load(key, vid)
        res = run_mass_key(X, ctx, model, key, device=device, with_loco=loco_all_keys)
        write_mass_key(res, out / "keys" / key)
        p = res["pooled"]
        rec = {"key": key, "val_mae_log2": res["val_mae_log2"], "in_domain_alpha": res["in_domain_alpha"],
               "n_train": res["n_train"], "n_val": res["n_val"], "embed_dim": int(X.shape[1]),
               "report_in_domain_test_mae_log2": p["in_domain_test"]["mae_log2"],
               "report_loco_mae_log2": p.get("loco", {}).get("mae_log2", float("nan")),
               "n_near_tie_folds": res.get("n_near_tie_folds", 0),
               "seconds": res["seconds"], "store_path": st.store_path(key)}
        _jsonl_append(part, rec)
        emit(f"[mass {model}] {key}: val={rec['val_mae_log2']:.4f} (report only: in-domain={rec['report_in_domain_test_mae_log2']:.4f} "
             f"LOCO={rec['report_loco_mae_log2']:.4f}) {res['seconds']:.0f}s")
    cands = pd.DataFrame(_jsonl_read(part))
    cands = cands[cands["key"].isin(st.keys)]
    cands["key"] = pd.Categorical(cands["key"], categories=st.keys, ordered=True)
    cands = cands.sort_values("key").reset_index(drop=True)
    cands["key"] = cands["key"].astype(str)
    ranked = rank_mass(cands)
    best = ranked.iloc[0]["key"]
    if not loco_all_keys:
        X = st.load(best, vid)
        write_mass_key(run_mass_key(X, ctx, model, best, device=device, with_loco=True), out / "keys" / best)
    sel = write_selected(ranked, out, task="mass", model=model, extra={
        "store_path": st.store_path(best), "excluded_store_keys": st.excluded_keys, "device": device,
        "readout": "fit_ridge_probe_torch (GPU fp64 exact ridge; = the v1 MASS_PROBE_DEVICE=cuda path)",
        "readout_config": READOUT_CONFIG})
    meta = st.meta or {}
    info = _model_info(model, "mass", meta, {"embed_dim": st.embed_dim(best), "n_candidates": len(st.keys),
                                             "store_metadata_selected": {k: v for k, v in st.store_metadata(best).items()
                                                                         if k in ("image_size", "geometry", "model",
                                                                                  "arch", "approx_params_m")}})
    (out / "model_info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    (out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
    emit(f"[mass {model}] selected {best} (val={sel['selected_val']:.4f}, {len(st.keys)} candidates, {time.time() - t0:.0f}s)")
    return sel


def _val_summary(hp: pd.DataFrame) -> Dict[str, float]:
    r3 = hp[hp.readout == "R3"].set_index("split_name")["val_bacc"]
    rec = {f"val_bacc_R3_{s}": float(r3.get(s, np.nan)) for s in SPLITS}
    rec["val_bacc_R3_S2_mean"] = float(np.mean([r3[f"S2_f{k}"] for k in S2_FOLDS_ALL]))
    return rec


def _superseded(out: Path, tag: str) -> Path:
    """Move an old result directory to results/.../_superseded/ (not deleted, for traceability); returns the new location."""
    root = out.parents[2] / "_superseded" if out.parent.parent.name == "material" else out.parent / "_superseded"
    root.mkdir(parents=True, exist_ok=True)
    dst = root / f"{out.parent.name}_{out.name}_{tag}_{time.strftime('%Y%m%d-%H%M%S')}"
    out.rename(dst)
    return dst


def run_material_model(model: str, ds: str, model_dir: Path, out_root: Path, ctx: MT.MaterialContext, *,
                       device: str = "cuda", drop_keys: Optional[set] = None, emit: Callable[[str], None] = print,
                       force: bool = False, final_readouts: Sequence[str] = ("R3", "R1", "R0"),
                       union_head: Optional[Dict[str, Any]] = None, min_hard: Optional[int] = None) -> Dict:
    """``union_head``: the file header returned by load_drop_keys (status / sha256); if a completed result used another
    version of the drop set (different sha) -> the old directory is moved to _superseded/ and rerun (provisional -> final).
    ``min_hard``: material valid threshold (None = store valid column = >= 1).
    Models not in the global drop set (the naflex-256 material sensitivity row): their own invalid instances are removed
    additionally (affects only their own row, labelled "different pair set")."""
    from .invalid_union import union_eligibility

    out = out_root / "material" / ds / model
    union_sha = (union_head or {}).get("sha256")
    union_status = (union_head or {}).get("status")
    if (out / "DONE").is_file() and not force:
        old = json.loads((out / "summary.json").read_text(encoding="utf-8")) if (out / "summary.json").is_file() else {}
        if ctx.mode != "v2" or union_sha is None or old.get("union_sha256") == union_sha:
            emit(f"[{ds} {model}] already done, skipping")
            return json.loads((out / "selected.json").read_text(encoding="utf-8"))
        dst = _superseded(out, f"union{str(old.get('union_sha256'))[:8]}")
        emit(f"[{ds} {model}] drop set updated ({str(old.get('union_sha256'))[:8]}/{old.get('union_status')} -> "
             f"{union_sha[:8]}/{union_status}), old results moved to {dst}, rerunning")
    elif force and out.is_dir():
        _superseded(out, "force")
    elif out.is_dir() and (out / "run_union.json").is_file():
        prev = json.loads((out / "run_union.json").read_text(encoding="utf-8"))
        if prev.get("union_sha256") != union_sha or prev.get("min_hard") != min_hard:
            _superseded(out, "partial")
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_union.json").write_text(json.dumps({"union_sha256": union_sha, "union_status": union_status,
                                                    "min_hard": min_hard}), encoding="utf-8")
    st = MaterialStore.open(model, ds, model_dir, ctx.canon, min_hard=min_hard)
    own_invalid = np.flatnonzero(~st.valid)
    eligible, why = union_eligibility(model, st.meta or {}, ds)
    pair_set_differs, n_extra = False, 0
    if ctx.mode == "v2":
        kc = ["image_id"] if ds == "abo" else ["image_id", "ann_id"]
        keys = [tuple(x) if len(kc) > 1 else x[0] for x in ctx.canon.loc[own_invalid, kc].itertuples(index=False)]
        keys = [k if ds == "abo" else (int(k[0]), int(k[1])) for k in keys]
        miss = [k for k in keys if k not in drop_keys]
        if miss and eligible:
            raise RuntimeError(f"[{ds} {model}] {len(miss)} instances invalid for this model are not in the global drop set (rebuild the union first): {miss[:3]}")
        if miss:
            pair_set_differs, n_extra = True, len(miss)
            ctx = MT.build_material_context(ds, mode="v2", drop_keys=set(drop_keys) | set(miss))
            emit(f"[{ds} {model}] not in the global drop set ({why}); additionally removed {n_extra} own invalid instances -> different pair set")
    rows = ctx.rows_in_use()
    part = out / "candidates_partial.jsonl"
    done = {r["key"] for r in _jsonl_read(part)}
    t0 = time.time()
    for key in st.keys:
        if key in done:
            continue
        F = st.load(key)
        res = MT.evaluate_key(F, ctx, model, key, readouts=("R3",), check_rows=rows, device=device)
        hp = pd.DataFrame(res["hp"])
        met = pd.DataFrame(res["metrics"])
        rec = {"key": key, **_val_summary(hp), "embed_dim": int(F.shape[1]), "seconds": res["seconds"]}
        sm = MT.summarize_key(met, ds, S2_UU_FOLDS[ds])
        rec.update({"report_test_S2uu_R3_mean": sm["S2uu_R3_mean"], "report_test_S1_R3": sm["S1_R3_bacc"],
                    "report_test_S3_R3": sm["S3_R3_bacc"]})
        met.drop(columns=[c for c in ("extra",) if c in met.columns]).to_csv(
            out / "metrics_R3_allkeys.csv", mode="a", header=not (out / "metrics_R3_allkeys.csv").is_file(), index=False)
        _jsonl_append(part, rec)
        emit(f"[{ds} {model}] {key}: val S2 mean={rec['val_bacc_R3_S2_mean']:.4f} S1={rec['val_bacc_R3_S1']:.4f} "
             f"(report only: test S2uu={rec['report_test_S2uu_R3_mean']:.4f}) {res['seconds']:.1f}s")
    cands = pd.DataFrame(_jsonl_read(part))
    cands = cands[cands["key"].isin(st.keys)]
    cands["key"] = pd.Categorical(cands["key"], categories=st.keys, ordered=True)
    cands = cands.sort_values("key").reset_index(drop=True)
    cands["key"] = cands["key"].astype(str)
    ranked = rank_material(cands)
    best = str(ranked.iloc[0]["key"])
    F = st.load(best)
    t1 = time.time()
    res = MT.evaluate_key(F, ctx, model, best, readouts=tuple(final_readouts), keep_predictions=True, check_rows=rows,
                          device=device)
    met = pd.DataFrame(res["metrics"])
    hp = pd.DataFrame(res["hp"])
    hp["extra"] = hp["extra"].map(lambda d: json.dumps(d, default=float, ensure_ascii=False))
    met.to_csv(out / "metrics.csv", index=False)
    hp.to_csv(out / "hyperparams.csv", index=False)
    res["predictions"].to_parquet(out / "predictions.parquet", index=False)
    sm = MT.summarize_key(met, ds, S2_UU_FOLDS[ds])
    summ = {"protocol_version": PROTOCOL_VERSION, "dataset": ds, "model": model, "selected_key": best,
            "mode": ctx.mode, "drop": ctx.drop_desc if ctx.mode == "v1" else {"n_drop_instances": len(drop_keys)},
            "union_status": union_status, "union_sha256": union_sha, "union_path": (union_head or {}).get("path"),
            "min_hard": min_hard if min_hard is not None else 1, "union_eligible": bool(eligible),
            "union_eligibility_reason": why, "pair_set_differs": pair_set_differs, "n_extra_dropped_own_invalid": n_extra,
            "n_own_invalid": int(own_invalid.size), "final_readout_seconds": round(time.time() - t1, 1), **sm}
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=float, ensure_ascii=False), encoding="utf-8")
    sel = write_selected(ranked, out, task="material", model=model, extra={
        "dataset": ds, "mode": ctx.mode, "excluded_store_keys": st.excluded_keys, "device": device,
        "union_status": union_status, "union_sha256": union_sha, "pair_set_differs": pair_set_differs,
        "readout": "R3 = l2 -> PCA-whiten(64) -> LDA -> cosine (torch fp64, replicating sklearn 1.7 step by step); key selection uses R3 only"})
    info = _model_info(model, f"material_{ds}", st.meta or st.store_meta(), {"embed_dim": int(F.shape[1]),
                                                                             "n_candidates": len(st.keys)})
    (out / "model_info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    (out / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
    emit(f"[{ds} {model}] selected {best} (val={sel['selected_val']:.4f}); test S2uu R3={sm.get('S2uu_R3_mean', float('nan')):.4f} "
         f"R1={sm.get('S2uu_R1_mean', float('nan')):.4f}; {time.time() - t0:.0f}s")
    return sel
