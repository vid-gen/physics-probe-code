"""Summaries: build leaderboards (with CIs, MAE / constant baseline, tie labels) and text tables from the per-model
results under results/v2_fair/.

All models' numbers are computed by the same set of functions (mass.summarize_group, ci.*, material.summarize_key);
tables are rendered only from CSVs.
"""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .ci import TIE_RULE, DyadicFoldBootstrap, mass_mae_ci, mass_paired_diff_ci
from .config import BOOT_REPS, BOOT_SEED, S2_UU_FOLDS, V1_LEADERBOARDS

V1_ALIASES = {
    "mass": {"siglip2_so400m_naflex": "siglip2_so400m_naflex256"},
    "material": {"qwen25vl_7b_vision": "qwen2.5-vl-7b-vision", "siglip2_so400m_naflex1024": "siglip2_so400m_naflex",
                 "siglip2_so400m_naflex": None},
}
V1_NOTES = {
    "material": {
        "siglip2_so400m_naflex1024": "main material naflex row (naflex-1024); the v1 material naflex row is this configuration",
        "siglip2_so400m_naflex": "material sensitivity row (naflex-256, 16x16 grid, unranked, not in the global drop set, different pair set); no v1 row",
    },
    "mass": {"siglip2_so400m_naflex": "main mass naflex row (naflex-256)"},
}


def _read_json(p: Path) -> Dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def _v1_lookup(kind: str) -> Dict[str, Dict[str, Any]]:
    p = V1_LEADERBOARDS[kind]
    if not p.is_file():
        return {}
    df = pd.read_csv(p)
    return {str(r["encoder"]): r.to_dict() for _, r in df.iterrows()}


def _v1_row(v1: Dict[str, Dict[str, Any]], model: str, task: str) -> Optional[Dict[str, Any]]:
    al = V1_ALIASES["mass" if task == "mass" else "material"]
    name = al[model] if model in al else model
    return None if name is None else v1.get(name)


def _v1_params(model: str) -> float:
    """Parameter count in the v1 leaderboard (for the "differs from v1" note)."""
    for kind in ("mass", "paco", "abo"):
        r = _v1_row(_v1_lookup(kind), model, kind)
        if r is not None and r.get("params_M") == r.get("params_M"):
            return float(r["params_M"])
    return float("nan")


def is_ranked(model: str, task: str, info: Dict[str, Any]) -> bool:
    from .config import MASS_UNRANKED_DEFAULT, MATERIAL_UNRANKED_DEFAULT
    from .stores import ranked_for_task

    r = ranked_for_task(info, task)
    if task == "mass":
        return bool(r) if r is not None else model not in MASS_UNRANKED_DEFAULT
    if model in MATERIAL_UNRANKED_DEFAULT:
        return False
    return bool(r) if r is not None else True


def _meta_fields(info: Dict[str, Any], v1row: Optional[Dict[str, Any]], task: str = "mass") -> Dict[str, Any]:
    from .config import PARAMS_OVERRIDE

    model = info.get("model", "")
    fam = info.get("family") or (v1row or {}).get("family") or "-"
    params = info.get("params_M", info.get("approx_params_m"))
    if params is None and v1row is not None:
        params = v1row.get("params_M")
    if params is None or params != params:
        params = _v1_params(model)
    pnote = ""
    if model in PARAMS_OVERRIDE:
        params, pnote = PARAMS_OVERRIDE[model]
    side = info.get("input_side")
    if side is None:
        sm = info.get("store_metadata_selected") or {}
        side = sm.get("image_size")
    return {"family": fam, "params_M": params if params is not None and params == params else np.nan,
            "params_note": pnote, "input_side": side if side is not None else "-",
            "ranked": is_ranked(model, task, info),
            "display_name": info.get("display_name", ""), "note": info.get("note", "")}


def mass_leaderboard(results_root: Path, n_reps: int = BOOT_REPS, seed: int = BOOT_SEED) -> pd.DataFrame:
    root = results_root / "mass136"
    v1 = _v1_lookup("mass")
    rows, errs = [], {}
    for d in sorted(p for p in root.glob("*") if (p / "DONE").is_file()) if root.is_dir() else []:
        model = d.name
        sel = _read_json(d / "selected.json")
        info = _read_json(d / "model_info.json")
        key = sel["selected_key"]
        pred = pd.read_parquet(d / "keys" / key / "predictions_per_image.parquet")
        rec: Dict[str, Any] = {"model": model, "selected_key": key, "n_candidates": sel["n_candidates"],
                               "val_mae_log2": sel["selected_val"], "dataset": "mass136 single frame"}
        rec.update(_meta_fields({**info, "model": model}, _v1_row(v1, model, "mass"), "mass"))
        for proto, tag in (("loco", "loco"), ("in_domain_test", "in_domain")):
            p = pred[pred.protocol == proto].sort_values("row_id", kind="stable")
            if p.empty:
                continue
            ae = p["abs_err_log2"].to_numpy(np.float64)
            ci = mass_mae_ci(ae, n_reps, seed)
            const = float(np.mean(np.abs(p["const_pred_log2"].to_numpy(np.float64) - p["gt_log2"].to_numpy(np.float64))))
            from mass_probe.evaluation.metrics import spearman_rho

            rec.update({f"{tag}_n": int(len(p)), f"{tag}_mae_log2": ci.point, f"{tag}_ci95_low": ci.lo,
                        f"{tag}_ci95_high": ci.hi, f"{tag}_const_mae_log2": const,
                        f"{tag}_mae_over_const": ci.point / const,
                        f"{tag}_within2x": float(np.mean(p["abs_err_log2"].to_numpy() <= 1.0)),
                        f"{tag}_spearman": spearman_rho(p["gt_log2"].to_numpy(np.float64), p["pred_log2"].to_numpy(np.float64))})
            if tag == "loco":
                rec["n_loco_folds"] = int(p["condition"].nunique())
                errs[model] = (p["row_id"].to_numpy(), ae)
        rows.append(rec)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values(["ranked", "loco_mae_log2", "in_domain_mae_log2"], ascending=[False, True, True],
                        kind="stable").reset_index(drop=True)
    rk = df["ranked"].to_numpy()
    df["rank"] = np.where(rk, np.cumsum(rk), 0).astype(int)
    df["tie_with_prev"] = False
    for c in ("diff_vs_prev", "diff_ci95_low", "diff_ci95_high"):
        df[c] = np.nan
    order = df.loc[df.ranked, "model"].tolist()
    for i in range(1, len(order)):
        a, b = order[i - 1], order[i]
        ra, ea = errs[a]
        rb, eb = errs[b]
        if not np.array_equal(ra, rb):
            raise RuntimeError(f"mass paired bootstrap: LOCO sample sets of {a} and {b} differ")
        dci = mass_paired_diff_ci(eb, ea, n_reps, seed)
        j = df.index[df.model == b][0]
        df.loc[j, ["diff_vs_prev", "diff_ci95_low", "diff_ci95_high"]] = [dci.point, dci.lo, dci.hi]
        df.loc[j, "tie_with_prev"] = dci.contains(0.0)
    df["v1_rank"] = [(_v1_row(v1, m, "mass") or {}).get("rank", np.nan) for m in df.model]
    df["v1_key"] = [(_v1_row(v1, m, "mass") or {}).get("layer", "") for m in df.model]
    df["v1_loco_mae_log2"] = [(_v1_row(v1, m, "mass") or {}).get("loco_mae_log2", np.nan) for m in df.model]
    df["v1_note"] = [V1_NOTES["mass"].get(m, "") for m in df.model]
    return df


def _uu_preds(d: Path, ds: str, readout: str = "R3") -> pd.DataFrame:
    p = pd.read_parquet(d / "predictions.parquet")
    p = p[(p.readout == readout) & (p.test_kind == "unseen_unseen") & (p.fold.isin(S2_UU_FOLDS[ds]))]
    return p.sort_values(["fold", "pair_id"], kind="stable").reset_index(drop=True)


def material_leaderboard(results_root: Path, ds: str, n_reps: int = BOOT_REPS, seed: int = BOOT_SEED) -> pd.DataFrame:
    root = results_root / "material" / ds
    v1 = _v1_lookup(ds)
    rows, preds = [], {}
    for d in sorted(p for p in root.glob("*") if (p / "DONE").is_file()) if root.is_dir() else []:
        model = d.name
        sel = _read_json(d / "selected.json")
        summ = _read_json(d / "summary.json")
        info = _read_json(d / "model_info.json")
        rec = {"model": model, "selected_key": sel["selected_key"], "n_candidates": sel["n_candidates"],
               "val_bacc_R3_S2_mean": sel["selected_val"], "mode": summ.get("mode")}
        rec.update({k: v for k, v in summ.items() if k.startswith(("S2uu_", "S1_", "S3_", "n_pairs"))})
        rec.update(_meta_fields({**info, "model": model}, _v1_row(v1, model, "material"), ds))
        rec.update({"union_status": summ.get("union_status"), "union_sha256": summ.get("union_sha256"),
                    "min_hard": summ.get("min_hard", 1), "pair_set_differs": bool(summ.get("pair_set_differs", False)),
                    "n_extra_dropped_own_invalid": summ.get("n_extra_dropped_own_invalid", 0),
                    "n_own_invalid": summ.get("n_own_invalid")})
        if rec["pair_set_differs"] and rec["ranked"]:
            raise RuntimeError(f"{ds}/{model}: rows whose pair set differs from the main leaderboard cannot be ranked")
        rows.append(rec)
        preds[model] = _uu_preds(d, ds)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    differs = set(df.loc[df.pair_set_differs, "model"])
    main = [m for m in preds if m not in differs]
    if not main:
        raise RuntimeError(f"{ds}: no model uses the global pair set")
    ref = preds[main[0]]
    for m in main:
        p = preds[m]
        if not (np.array_equal(p.pair_id.to_numpy(), ref.pair_id.to_numpy())
                and np.array_equal(p.fold.to_numpy(), ref.fold.to_numpy())):
            raise RuntimeError(f"{ds}: S2uu test pairs of {m} differ from the other models (inconsistent drop set?)")
    from mass_probe.evaluation.bootstrap import percentile_ci

    def _boot(ref_p):
        return DyadicFoldBootstrap(ref_p.image_id_a.astype(str).to_numpy(), ref_p.image_id_b.astype(str).to_numpy(),
                                   ref_p.fold.to_numpy(), ref_p.label.to_numpy(), n_reps, seed)

    boot = _boot(ref)
    samples = dict(zip(main, boot.bacc_mean_samples([preds[m].pred.to_numpy() for m in main])))
    boots = {m: boot for m in main}
    for m in differs:
        b = _boot(preds[m])
        samples[m] = b.bacc_mean_samples([preds[m].pred.to_numpy()])[0]
        boots[m] = b
    for m in preds:
        lo, hi = percentile_ci(samples[m])
        j = df.index[df.model == m][0]
        df.loc[j, ["S2uu_R3_ci95_low", "S2uu_R3_ci95_high"]] = [lo, hi]
        pt = boots[m].point(preds[m].pred.to_numpy())
        if abs(pt - df.loc[j, "S2uu_R3_mean"]) > 1e-12:
            raise RuntimeError(f"{ds}/{m}: recomputed S2uu point estimate is inconsistent {pt} vs {df.loc[j, 'S2uu_R3_mean']}")
    df = df.sort_values(["ranked", "S2uu_R3_mean", "S1_R3_bacc"], ascending=[False, False, False],
                        kind="stable").reset_index(drop=True)
    rk = df["ranked"].to_numpy()
    df["rank"] = np.where(rk, np.cumsum(rk), 0).astype(int)
    df["tie_with_prev"] = False
    for c in ("diff_vs_prev", "diff_ci95_low", "diff_ci95_high"):
        df[c] = np.nan
    order = df.loc[df.ranked, "model"].tolist()
    for i in range(1, len(order)):
        a, b = order[i - 1], order[i]
        lo, hi = percentile_ci(samples[a] - samples[b])
        j = df.index[df.model == b][0]
        df.loc[j, ["diff_vs_prev", "diff_ci95_low", "diff_ci95_high"]] = [
            float(df.loc[df.model == a, "S2uu_R3_mean"].iloc[0] - df.loc[j, "S2uu_R3_mean"]), lo, hi]
        df.loc[j, "tie_with_prev"] = bool(np.isfinite(lo) and lo <= 0.0 <= hi)
    df["v1_rank"] = [(_v1_row(v1, m, "material") or {}).get("rank", np.nan) for m in df.model]
    df["v1_key"] = [(_v1_row(v1, m, "material") or {}).get("layer", "") for m in df.model]
    df["v1_S2uu_R3_mean"] = [(_v1_row(v1, m, "material") or {}).get("S2uu_R3_mean", np.nan) for m in df.model]
    df["v1_note"] = [V1_NOTES["material"].get(m, "") for m in df.model]
    return df


def _w(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in str(s))


def _pad(s: Any, width: int, right: bool) -> str:
    s = str(s)
    gap = max(0, width - _w(s))
    return (" " * gap + s) if right else (s + " " * gap)


def render_table(header: Sequence[str], rows: Sequence[Sequence[Any]], right: Sequence[bool]) -> List[str]:
    widths = [max([_w(h)] + [_w(r[i]) for r in rows]) for i, h in enumerate(header)]
    line = "  ".join(_pad(h, widths[i], right[i]) for i, h in enumerate(header))
    out = [line, "-" * _w(line)]
    for r in rows:
        out.append("  ".join(_pad(r[i], widths[i], right[i]) for i in range(len(header))))
    return out


def f4(x) -> str:
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{float(x):.4f}"


def fci(lo, hi) -> str:
    return "-" if not (np.isfinite(lo) and np.isfinite(hi)) else f"[{lo:.4f}, {hi:.4f}]"


def fparams(x, note: str = "") -> str:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "-"
    return "-" if not np.isfinite(x) else f"{x:.1f}" + ("†" if note else "")


def _footnotes(df: pd.DataFrame) -> List[str]:
    out = []
    for _, r in df.iterrows():
        if isinstance(r.get("params_note"), str) and r.get("params_note"):
            out.append(f"† {r['model']} parameter count: {r['params_note']}.")
    return out


def _status_banner(df: pd.DataFrame) -> List[str]:
    if "union_status" not in df.columns:
        return []
    st = sorted(set(str(x) for x in df["union_status"].dropna()))
    if st and st != ["final"]:
        return [f"[NOTE] material global drop set status = {'/'.join(st)} (not final): this table is a provisional result, to be rerun once all >= 512 grid models are done."]
    return []


def _rank_str(r) -> str:
    return "-" if int(r["rank"]) == 0 else str(int(r["rank"]))


def _tie_str(r) -> str:
    if int(r["rank"]) <= 1:
        return ""
    return "tie" if bool(r["tie_with_prev"]) else ""


MASS_HEAD = [
    "Mass probe summary table v2 (protocol v2_fair; ridge linear regression of log2 mass): lower MAE_log2 is better; within2x (fraction of predictions within 2x of the truth) and spearman: higher is better.",
    "LOCO = leave-one-category-out extrapolation (49 folds, hold-out threshold >= 15 images, 2045 images in total); in-domain = same-distribution test set (216 images); samples = 2049 valid rows of the abo_mass136 manifest, identical row by row for all models.",
    "What protocol v2 unifies (identical for all models):",
    "  (1) images and geometry: same manifest images and masks, letterboxed on white keeping the aspect ratio to each model's native input side (see the 'input side' column; native model differences are not unified);",
    "  (2) pooling: soft-occupancy weighting (patch_occupancy + pooled_from_patch_weights), including SAM3;",
    "  (3) candidate keys: image encoders {L/4, L/2, 3L/4, L} (vggt {L6, L12, L18, L24, enc}), a single noiseless forward; diffusion/flow/video = the 5 v1 positions x equal-SNR σ grid",
    "     {0, .150, .255, .420, .671} (averaged over K=4 noises);",
    "  (4) key selection: the same function, selecting only by in-domain val MAE_log2 (ties -> lower noise -> candidate order); test and LOCO do not take part in selection;",
    "  (5) readout: GPU fp64 exact ridge (StandardScaler(train), alpha in 1e-6..1e6 selected on val; a relative val MAE difference <= 1e-12 counts as a tie -> take the largest alpha, deterministic);",
    "  (6) metrics and CIs: the same function; 95% CI = per-image bootstrap (B=2000, seed 0, percentile);",
    "  (7) this table is generated in one step by summary_tables/v2/make_tables_v2.py from results/v2_fair/.",
    "MAE/const = model MAE_log2 / constant-baseline MAE_log2 (constant = mean log2 mass of each fold's training set; LOCO constant baseline ~ 3.44, in-domain ~ 3.42); lower is better, 1 = no better than the constant.",
    "vs previous rank: " + TIE_RULE + " The bracket gives the paired 95% CI of the LOCO MAE difference to the previous rank.",
]


def render_mass(df: pd.DataFrame) -> List[str]:
    header = ["rank", "model", "family", "params(M)", "input side", "dataset", "n(LOCO/in-domain)", "#candidates", "selected layer/key",
              "LOCO MAE_log2", "LOCO 95%CI", "LOCO MAE/const", "vs previous", "diff 95%CI", "LOCO within2x", "LOCO spearman",
              "in-domain MAE_log2", "in-domain 95%CI", "in-domain MAE/const", "in-domain within2x", "in-domain spearman"]
    right = [True, False, False, True, True, False, True, True, False, True, False, True, False, False, True, True,
             True, False, True, True, True]
    rows = []
    for _, r in df.iterrows():
        rows.append([_rank_str(r), r["model"], r["family"], fparams(r["params_M"], r.get("params_note", "")),
                     r["input_side"], r["dataset"],
                     f"{int(r['loco_n'])}/{int(r['in_domain_n'])}", int(r["n_candidates"]), r["selected_key"],
                     f4(r["loco_mae_log2"]), fci(r["loco_ci95_low"], r["loco_ci95_high"]), f4(r["loco_mae_over_const"]),
                     _tie_str(r), fci(r["diff_ci95_low"], r["diff_ci95_high"]) if int(r["rank"]) > 1 else "",
                     f4(r["loco_within2x"]), f4(r["loco_spearman"]), f4(r["in_domain_mae_log2"]),
                     fci(r["in_domain_ci95_low"], r["in_domain_ci95_high"]), f4(r["in_domain_mae_over_const"]),
                     f4(r["in_domain_within2x"]), f4(r["in_domain_spearman"])])
    return MASS_HEAD + _footnotes(df) + [""] + render_table(header, rows, right)


MAT_HEAD = [
    "Material probe summary table v2 (protocol v2_fair; balanced accuracy bacc of pairwise same-material judgement, higher is better): S2uu = unseen materials (headline metric; mean over 4 ABO folds and 3 PACO folds),",
    "S1 = seen materials, S3 = between objects of the same category; R3 = l2 -> PCA-whiten(64) -> LDA -> cosine readout (main), R1 = logistic-regression readout on [|a-b|, a*b].",
    "Ranked by PACO S2uu R3 descending; ABO rank / PACO rank are the ranks by S2uu R3 within each dataset.",
    "What protocol v2 unifies (identical for all models):",
    "  (1) pairs and folds: the v1 S1/S2/S3 pair tables and fold definitions are unchanged;",
    "  (2) invalid instances: an instance with fewer than {MIN_HARD} hard patches (occupancy >= 0.5) on a model's validity grid (stride-16 level) is invalid; global drop set = union of the invalid instances of all ranked models with grids at the >= 512 side level",
    "     (>= 500: 504/512/518/1008/1024) + data defects ({UNION_FILE}),",
    "     all ranked models drop the same set of pairs (also removed from R3 training instances), no more mean or zero-vector filling -> the test pairs of all main-leaderboard models are identical pair by pair;",
    "     the naflex-256 material row (16x16 grid) is a sensitivity row: unranked, not in the union, its own invalid pairs are additionally dropped (note 'different pair set'); main naflex material row = naflex-1024;",
    "  (3) images and geometry: whole image, letterboxed keeping the aspect ratio to each model's native side (diffusion/flow 512, image models native; see the 'input side' column), centroid square cropping removed;",
    "  (4) pooling: the v1 _siglip_object_weights rule, unified across all models;",
    "  (5) candidate keys: image encoders {L/4, L/2, 3L/4, L} (vggt {L6, L12, L18, L24, enc}); diffusion/flow/video = 5 positions x equal-SNR σ {0, .150, .255, .420};",
    "  (6) key selection: the same function, selecting only by the mean R3 val bacc over the S2 folds (f0-f3) (ties -> S1 R3 val -> lower noise -> candidate order); test is not used;",
    "  (7) readout: all GPU fp64 (R3 PCA/LDA replicate sklearn 1.7 step by step, per-pair score difference to CPU <= 1e-13; R1 is an exact Newton solution);",
    "  (8) CI: dyadic image-cluster bootstrap (each replicate resamples test images with replacement, pair weight = product of the draw counts of its two images; B=2000, seed 0);",
    "  (9) this table is generated in one step by summary_tables/v2/make_tables_v2.py.",
    "vs previous rank (by PACO): " + TIE_RULE,
]


def render_material(abo: pd.DataFrame, paco: pd.DataFrame, min_hard: int = 1,
                    union_file: str = "data/manifests/material_invalid_union_v2.json") -> List[str]:
    a = abo.set_index("model") if not abo.empty else pd.DataFrame()
    p = paco.set_index("model") if not paco.empty else pd.DataFrame()
    models = list(paco.model) + [m for m in (abo.model if not abo.empty else []) if m not in set(paco.model)]
    header = ["rank", "model", "family", "input side", "ABO selected layer/key", "PACO selected layer/key", "ABO S2uu R3", "ABO 95%CI",
              "ABO S2uu R1", "ABO S1 R3", "ABO S3 R3", "PACO S2uu R3", "PACO 95%CI", "vs previous", "diff 95%CI",
              "PACO S2uu R1", "PACO S1 R3", "PACO S3 R3", "ABO rank", "ABO vs previous", "PACO rank", "n_pairs S2uu(ABO/PACO)",
              "notes"]
    right = [True, False, False, True, False, False, True, False, True, True, True, True, False, False, False, True,
             True, True, True, False, True, True, False]
    rows = []
    for m in models:
        ra = a.loc[m] if m in a.index else None
        rp = p.loc[m] if m in p.index else None
        base = rp if rp is not None else ra
        g = lambda r, c: (r[c] if (r is not None and c in r.index) else np.nan)
        rank = int(rp["rank"]) if rp is not None else 0
        rows.append([
            str(rank) if rank > 0 else "-", m, base["family"], base["input_side"],
            ra["selected_key"] if ra is not None else "-", rp["selected_key"] if rp is not None else "-",
            f4(g(ra, "S2uu_R3_mean")), fci(g(ra, "S2uu_R3_ci95_low"), g(ra, "S2uu_R3_ci95_high")),
            f4(g(ra, "S2uu_R1_mean")), f4(g(ra, "S1_R3_bacc")), f4(g(ra, "S3_R3_bacc")),
            f4(g(rp, "S2uu_R3_mean")), fci(g(rp, "S2uu_R3_ci95_low"), g(rp, "S2uu_R3_ci95_high")),
            ("tie" if (rp is not None and rank > 1 and bool(rp["tie_with_prev"])) else ""),
            (fci(rp["diff_ci95_low"], rp["diff_ci95_high"]) if (rp is not None and rank > 1) else ""),
            f4(g(rp, "S2uu_R1_mean")), f4(g(rp, "S1_R3_bacc")), f4(g(rp, "S3_R3_bacc")),
            (str(int(ra["rank"])) if ra is not None and int(ra["rank"]) > 0 else "-"),
            ("tie" if (ra is not None and int(ra["rank"]) > 1 and bool(ra["tie_with_prev"])) else ""),
            (str(rank) if rank > 0 else "-"),
            f"{int(g(ra, 'n_pairs_S2uu')) if ra is not None else '-'}/{int(g(rp, 'n_pairs_S2uu')) if rp is not None else '-'}",
            _mat_note(ra, rp),
        ])
    both = pd.concat([x for x in (abo, paco) if not x.empty], ignore_index=True) if not (abo.empty and paco.empty) else abo
    head = [h.replace("{MIN_HARD}", str(min_hard)).replace("{UNION_FILE}", union_file) for h in MAT_HEAD]
    return _status_banner(both) + head + [""] + render_table(header, rows, right)


def _mat_note(ra, rp) -> str:
    notes = []
    for tag, r in (("ABO", ra), ("PACO", rp)):
        if r is not None and bool(r.get("pair_set_differs", False)):
            notes.append(f"{tag} different pair set (additionally dropped {int(r.get('n_extra_dropped_own_invalid', 0))} own invalid instances)")
    base = rp if rp is not None else ra
    if base is not None and isinstance(base.get("v1_note"), str) and base.get("v1_note"):
        notes.insert(0, base["v1_note"])
    return "; ".join(notes)


def rank_change(mass: pd.DataFrame, abo: pd.DataFrame, paco: pd.DataFrame) -> pd.DataFrame:
    models = []
    for df in (mass, paco, abo):
        if not df.empty:
            models += [m for m in df.model if m not in models]
    recs = []
    for m in models:
        rec: Dict[str, Any] = {"model": m}
        for tag, df in (("mass", mass), ("paco", paco), ("abo", abo)):
            r = df[df.model == m] if not df.empty else df
            if len(r):
                r = r.iloc[0]
                rec[f"{tag}_v1_rank"] = r["v1_rank"]
                rec[f"{tag}_v2_rank"] = int(r["rank"]) if int(r["rank"]) > 0 else np.nan
                rec[f"{tag}_delta"] = (rec[f"{tag}_v1_rank"] - rec[f"{tag}_v2_rank"]) if np.isfinite(
                    rec[f"{tag}_v1_rank"]) and np.isfinite(rec[f"{tag}_v2_rank"]) else np.nan
                rec[f"{tag}_v1_key"], rec[f"{tag}_v2_key"] = r["v1_key"], r["selected_key"]
                v1v = r.get("v1_loco_mae_log2", r.get("v1_S2uu_R3_mean", np.nan))
                v2v = r.get("loco_mae_log2", r.get("S2uu_R3_mean", np.nan))
                rec[f"{tag}_v1_value"], rec[f"{tag}_v2_value"] = v1v, v2v
                if tag != "mass" and r.get("v1_note"):
                    rec["note"] = r.get("v1_note")
        recs.append(rec)
    return pd.DataFrame(recs)


def render_rank_change(rc: pd.DataFrame, n_v2: Dict[str, int]) -> List[str]:
    head = ["v1 -> v2 rank comparison (v1 numbers from results/flow_probe/summary/leaderboard_*_with_flow.csv; v2 from results/v2_fair/).",
            "Rank change = v1 rank - v2 rank (positive = v2 moved up). Mass by LOCO MAE_log2, material by S2uu R3. "
            f"Number of ranked v2 models: mass {n_v2.get('mass', 0)}, PACO {n_v2.get('paco', 0)}, ABO {n_v2.get('abo', 0)}"
            " (23 each in v1; ranks are not directly comparable while v2 is incomplete).",
            "Reasons for the changes: see README_v2_fair.md (unified key-selection rule, unified geometry, unified removal of invalid instances, FLUX grid, readout backend)."]
    header = ["model", "mass v1", "mass v2", "change", "v1 key -> v2 key", "LOCO v1 -> v2", "PACO v1", "PACO v2", "change",
              "PACO key v1 -> v2", "S2uu R3 v1 -> v2", "ABO v1", "ABO v2", "change", "ABO key v1 -> v2", "notes"]
    right = [False, True, True, True, False, False, True, True, True, False, False, True, True, True, False, False]

    def iv(x):
        return "-" if x is None or not np.isfinite(float(x)) else f"{int(x)}"

    def dv(x):
        return "-" if x is None or not np.isfinite(float(x)) else f"{int(x):+d}"

    rows = []
    for _, r in rc.iterrows():
        g = lambda c: r[c] if c in r.index else np.nan
        row = [r["model"]]
        for tag in ("mass", "paco", "abo"):
            row += [iv(g(f"{tag}_v1_rank")), iv(g(f"{tag}_v2_rank")), dv(g(f"{tag}_delta")),
                    f"{g(f'{tag}_v1_key') if isinstance(g(f'{tag}_v1_key'), str) and g(f'{tag}_v1_key') else '-'} → "
                    f"{g(f'{tag}_v2_key') if isinstance(g(f'{tag}_v2_key'), str) else '-'}"]
            if tag in ("mass", "paco"):
                row.append(f"{f4(g(f'{tag}_v1_value'))} → {f4(g(f'{tag}_v2_value'))}")
        row.append(g("note") if isinstance(g("note"), str) else "")
        rows.append(row)
    return head + [""] + render_table(header, rows, right)


ATTRIB_LABELS = {"d_features": "features/protocol (geometry, pooling, precision, σ grid)", "d_backend_v1key": "readout backend / alpha tie",
                 "d_alpha_flip_v1": "near-tie alpha flip in LOCO folds (triggered by tiny feature differences)",
                 "d_dropset": "invalid-instance drop set", "d_selection": "key-selection rule"}


def rank_changes_attrib(mass: pd.DataFrame, abo: pd.DataFrame, paco: pd.DataFrame, results_root: Path) -> pd.DataFrame:
    """v1_to_v2_rank_changes.csv: ranks, metrics, Δ split as defined in attrib.py, counterfactual ranks under each hypothetical scenario, main cause."""
    from .attrib import V1_MASS_BACKEND, counterfactual_ranks, main_cause

    recs = []
    for task, df, lower in (("mass", mass, True), ("paco", paco, False), ("abo", abo, False)):
        if df.empty:
            continue
        sub = "mass" if task == "mass" else f"material_{task}"
        at = {m: _read_json(results_root / "attrib" / sub / f"{m}.json") for m in df.model}
        ranked = df[df.ranked]
        val_col = "loco_mae_log2" if task == "mass" else "S2uu_R3_mean"
        scen = {}
        if task == "mass":
            scen["rank_if_v1key_v1backend"] = {m: at[m].get("v1eq_v1backend_loco", np.nan) for m in ranked.model}
            scen["rank_if_v1key_gpu"] = {m: at[m].get("v1eq_gpu_loco", np.nan) for m in ranked.model}
            scen["rank_if_v2key_sklearn"] = {m: at[m].get("sel_sklearn_loco", np.nan) for m in ranked.model}
        else:
            scen["rank_if_v1key_v1drop"] = {m: at[m].get("v1eq_v1drop_S2uu_R3", np.nan) for m in ranked.model}
            scen["rank_if_v1key_v2drop"] = {m: at[m].get("v1eq_v2drop_S2uu_R3", np.nan) for m in ranked.model}
        cf = {}
        for k, vals in scen.items():
            v = {m: float(x) if x is not None else np.nan for m, x in vals.items()}
            cf[k] = counterfactual_ranks(v, lower) if all(np.isfinite(list(v.values()))) else {}
        for _, r in df.iterrows():
            m = r["model"]
            a = at.get(m) or {}
            v1v = r.get("v1_loco_mae_log2") if task == "mass" else r.get("v1_S2uu_R3_mean")
            v2v = r[val_col]
            rec = {"task": task, "model": m, "ranked_v2": bool(r["ranked"]),
                   "v1_rank": r["v1_rank"], "v2_rank": int(r["rank"]) if int(r["rank"]) > 0 else np.nan,
                   "v1_key": r["v1_key"], "v1eq_key": a.get("v1eq_key"), "v1eq_note": a.get("v1eq_note"),
                   "v2_key": r["selected_key"], "v1_value": v1v, "v2_value": v2v}
            rec["rank_delta_up"] = (rec["v1_rank"] - rec["v2_rank"]) if np.isfinite(rec["v1_rank"]) and np.isfinite(
                rec["v2_rank"]) else np.nan
            rec["value_delta"] = (v2v - v1v) if v1v is not None and np.isfinite(v1v) else np.nan
            parts = {}
            if task == "mass":
                rec["v1_backend"] = V1_MASS_BACKEND.get(m, "gpu")
                av, bv = a.get("v1eq_v1backend_loco"), a.get("v1eq_gpu_loco")
                rec["v2feat_v1key_v1backend"], rec["v2feat_v1key_gpu"] = av, bv
                if av is not None and v1v is not None and np.isfinite(v1v):
                    parts["d_features"] = av - v1v
                    fc = a.get("v1_alpha_flip_contrib")
                    rec["v1_alpha_flip_folds"] = ";".join(a.get("v1_alpha_flip_folds", []) or [])
                    rec["d_features_total"] = av - v1v
                    if fc is not None and np.isfinite(fc) and abs(fc) > 0:
                        parts["d_alpha_flip_v1"] = float(fc)
                        parts["d_features"] = av - v1v - float(fc)
                if av is not None and bv is not None:
                    parts["d_backend_v1key"] = bv - av
                if bv is not None:
                    parts["d_selection"] = v2v - bv
                rec["backend_gpu_minus_sklearn_at_v2key"] = (a["sel_gpu_loco"] - a["sel_sklearn_loco"]
                                                             if "sel_sklearn_loco" in a else np.nan)
                rec["n_alpha_mismatch_folds_at_v2key"] = len(a.get("sel_alpha_mismatch_folds", [])) if a else np.nan
                rec["alpha_mismatch_folds_at_v2key"] = ";".join(a.get("sel_alpha_mismatch_folds", []))
            else:
                av, bv = a.get("v1eq_v1drop_S2uu_R3"), a.get("v1eq_v2drop_S2uu_R3")
                rec["v2feat_v1key_v1drop"], rec["v2feat_v1key_v2drop"] = av, bv
                if av is not None and v1v is not None and np.isfinite(v1v):
                    parts["d_features"] = av - v1v
                if av is not None and bv is not None:
                    parts["d_dropset"] = bv - av
                if bv is not None:
                    parts["d_selection"] = v2v - bv
                rec["backend_gpu_minus_sklearn_at_v2key"] = 0.0
                rec["n_alpha_mismatch_folds_at_v2key"] = 0
                rec["pair_set_differs"] = bool(r.get("pair_set_differs", False))
            rec.update(parts)
            if parts and rec["value_delta"] == rec["value_delta"]:
                rec["decomp_residual"] = rec["value_delta"] - sum(parts.values())
            rec["main_cause"] = main_cause(parts, ATTRIB_LABELS)
            for k, mp in cf.items():
                rec[k] = mp.get(m, np.nan)
            recs.append(rec)
    return pd.DataFrame(recs)


def heat_long(results_root: Path) -> pd.DataFrame:
    """One row per (task, model, candidate key): val metrics (for key selection) + report-only test metrics (mass LOCO / in-domain; material S2uu/S1/S3 R3)."""
    from .stores import parse_key

    rows = []
    for task in ("mass", "abo", "paco"):
        base = results_root / ("mass136" if task == "mass" else f"material/{task}")
        if not base.is_dir():
            continue
        for d in sorted(p for p in base.iterdir() if (p / "DONE").is_file()):
            sel = _read_json(d / "selected.json")
            for c in sel.get("candidates", []):
                pos, noise, unit = parse_key(str(c["key"]))
                rec = {"task": task, "model": d.name, "key": c["key"], "position": pos, "noise": noise,
                       "noise_unit": unit, "val_rank": c.get("val_rank"), "selected": c["key"] == sel["selected_key"]}
                if task == "mass":
                    rec.update(val=c.get("val_mae_log2"), loco_mae_log2=c.get("report_loco_mae_log2"),
                               in_domain_mae_log2=c.get("report_in_domain_test_mae_log2"))
                else:
                    rec.update(val=c.get("val_bacc_R3_S2_mean"), S2uu_R3=c.get("report_test_S2uu_R3_mean"),
                               S1_R3=c.get("report_test_S1_R3"), S3_R3=c.get("report_test_S3_R3"))
                rows.append(rec)
    return pd.DataFrame(rows)
