"""R2-C: evaluate every similarity file in outputs/R2/sims/ (P0 and, when present, P1).

For each config (method, enc, pool, level, seed) with all 5 folds present the fold files are
concatenated (fold order) into out-of-fold (OOF) pairs, and metrics + material cluster-bootstrap
CIs (1000 replicates, seed 0; definition in touch_probe.metrics) are computed on:
  all pairs; pos_same_sensor / pos_cross_sensor (that positive stratum + all negatives);
  neg_same_category7 / neg_diff_category7 (all positives + that negative stratum).
Outputs (outputs/R2/):
  metrics.csv              one row per config (incomplete configs listed with status)
  metrics_per_fold.csv     point estimates per fold (no CI)
  subset_metrics.csv       one row per config x subset
  subset_contrasts.csv     paired (same replicate) AUROC differences between subsets and
                           seq - frame (same method/enc/pool/seed)
  paired_comparisons.csv   P1supcon - P0, P1pair - P0, P1supcon - P1pair (same enc/pool/level/seed)
  retrieval.csv            seq-level top-1 material hit rate (query -> other test sequences)
  hypotheses_verdict.csv   H1..H5 per configs/hypotheses_rct_material_cosine_probe.yaml
  eval_meta.json           files seen, config status, timings
  boot/<config>.npz        cached bootstrap replicates (keyed by sha256 of inputs + code)
Idempotent: re-running with unchanged inputs reproduces identical CSVs (cache or recompute).

Usage: PYTHONPATH=src python scripts/22_evaluate_sims.py
       [--jobs 10] [--no-cache]
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import hashlib
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from touch_probe import metrics as M

R1 = ROOT / "outputs" / "R1"
R2 = ROOT / "outputs" / "R2"
SIMS = R2 / "sims"
BOOT = R2 / "boot"
PAIR_COLS = ["a_id", "b_id", "label", "same_sensor", "same_category7", "fold"]
NAME_RE = re.compile(r"^(P0|P1supcon|P1pair)_([A-Za-z0-9.\-]+)_"
                     r"(patch_mean|register|cls)_(frame|seq)_seed(\d+)_fold(\d+)\.parquet$")
FEATURE_ALIASES = {"tvl-vitb-inofficial": "tvl-vitb_inofficial_{pool}.npy",
                   "tvl-vitb-indiff": "tvl-vitb_indiff_{pool}.npy"}
FOLDS = [0, 1, 2, 3, 4]
METHODS = ["P0", "P1supcon", "P1pair"]
SUBSETS = ["all", "pos_same_sensor", "pos_cross_sensor", "neg_same_category7",
           "neg_diff_category7"]
COMPARISONS = [("P1supcon", "P0"), ("P1pair", "P0"), ("P1supcon", "P1pair")]
SUBSET_CONTRASTS = [("pos_cross_sensor", "pos_same_sensor"),
                    ("neg_same_category7", "neg_diff_category7")]
DIFF_METRICS = ["auroc", "ap", "eer", "fpr_at_tpr90", "cohen_d", "bal_acc_best"]
MAIN = {"enc": "sparsh-dino-base", "pool": "patch_mean", "seed": 0}
CODE_FILES = [ROOT / "src" / "touch_probe" / "metrics.py", Path(__file__).resolve()]
KEY_COLS = ["method", "enc", "pool", "level", "seed"]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def code_hash() -> str:
    h = hashlib.sha256()
    for p in CODE_FILES:
        h.update(p.read_bytes())
    return h.hexdigest()


def stem(cfg: dict) -> str:
    return f"{cfg['method']}_{cfg['enc']}_{cfg['pool']}_{cfg['level']}_seed{cfg['seed']}"


def scan() -> tuple[dict[tuple, dict[int, Path]], list[str]]:
    configs: dict[tuple, dict[int, Path]] = {}
    unknown = []
    for p in sorted(SIMS.glob("*.parquet")):
        m = NAME_RE.match(p.name)
        if not m:
            unknown.append(p.name)
            continue
        method, enc, pool, level, seed, fold = m.groups()
        configs.setdefault((method, enc, pool, level, int(seed)), {})[int(fold)] = p
    return configs, unknown


def subset_mask(df: pd.DataFrame, subset: str) -> np.ndarray:
    lab = df.label.to_numpy() == 1
    ss = df.same_sensor.to_numpy().astype(bool)
    sc = df.same_category7.to_numpy().astype(bool)
    if subset == "all":
        return np.ones(len(df), dtype=bool)
    if subset == "pos_same_sensor":
        return ~lab | ss
    if subset == "pos_cross_sensor":
        return ~lab | ~ss
    if subset == "neg_same_category7":
        return lab | sc
    if subset == "neg_diff_category7":
        return lab | ~sc
    raise ValueError(subset)


def load_oof(files: dict[int, Path]) -> pd.DataFrame:
    parts = []
    for k in FOLDS:
        d = pd.read_parquet(files[k])
        missing = [c for c in PAIR_COLS + ["sim"] if c not in d.columns]
        if missing:
            raise ValueError(f"{files[k].name}: missing columns {missing}")
        if not (d.fold == k).all():
            raise ValueError(f"{files[k].name}: fold column != {k}")
        if not np.all(np.isfinite(d.sim.to_numpy())):
            raise ValueError(f"{files[k].name}: non-finite sim")
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def pairs_hash(df: pd.DataFrame) -> str:
    h = hashlib.sha256()
    for c in ["a_id", "b_id", "label", "same_sensor", "same_category7", "fold"]:
        h.update(pd.util.hash_pandas_object(df[c], index=False).to_numpy().tobytes())
    return h.hexdigest()


def check_against_r1_pairs(files: dict[int, Path], level: str, seed: int) -> str:
    """Row count / order check vs outputs/R1/pairs (only exists for split seed 0)."""
    out = []
    for k in FOLDS:
        ref_p = R1 / "pairs" / f"{level}_seed{seed}_fold{k}.parquet"
        if not ref_p.exists():
            return "no_R1_pairs_file"
        ref = pd.read_parquet(ref_p)
        d = pd.read_parquet(files[k], columns=PAIR_COLS)
        ok = len(ref) == len(d) and all(np.array_equal(ref[c].to_numpy(), d[c].to_numpy())
                                        for c in PAIR_COLS)
        out.append(ok)
    return "match" if all(out) else "MISMATCH"


def evaluate_config(cfg: dict, files: dict[int, Path], chash: str, use_cache: bool) -> dict:
    """Bootstrap all subsets of one config (runs in a worker)."""
    in_hash = hashlib.sha256(("".join(sha256_file(files[k]) for k in FOLDS) + chash)
                             .encode()).hexdigest()
    cache = BOOT / f"{stem(cfg)}.npz"
    if use_cache and cache.exists():
        z = np.load(cache, allow_pickle=True)
        if str(z["in_hash"]) == in_hash:
            return {k: z[k] for k in z.files} | {"from_cache": True}
    t0 = time.time()
    df = load_oof(files)
    uni = M.PairUniverse(df.a_id.to_numpy(), df.b_id.to_numpy(), df.label.to_numpy())
    sim = df.sim.to_numpy().astype(np.float64)
    res: dict = {"in_hash": in_hash, "pairs_hash": pairs_hash(df),
                 "materials": uni.materials.astype(str), "n_boot": uni.n_boot,
                 "r1_check": check_against_r1_pairs(files, cfg["level"], cfg["seed"])}
    for sub in SUBSETS:
        mask = subset_mask(df, sub)
        point, reps = M.bootstrap_metrics(uni, sim, mask)
        res[f"point_{sub}"] = np.array([point[m] for m in M.METRIC_NAMES])
        res[f"reps_{sub}"] = reps
        lab = df.label.to_numpy()[mask] == 1
        res[f"n_{sub}"] = np.array([mask.sum(), lab.sum(), (~lab).sum()])
    res["best_thr"] = np.array(M.best_threshold(sim, df.label.to_numpy()))
    pf = []
    for k in FOLDS:
        m = df.fold.to_numpy() == k
        r = M.pair_metrics(sim[m], df.label.to_numpy()[m])
        pf.append([r[x] for x in M.METRIC_NAMES] + [m.sum(), df.label.to_numpy()[m].sum()])
    res["per_fold"] = np.array(pf, dtype=np.float64)
    res["seconds"] = np.array(time.time() - t0)
    BOOT.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp.npz")
    np.savez(tmp, **res)
    os.replace(tmp, cache)
    return res | {"from_cache": False}


def _load_p0_helpers():
    spec = importlib.util.spec_from_file_location("eval_p0", ROOT / "scripts" / "20_eval_p0.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def find_features(enc: str, pool: str, n_rows: int) -> Path | None:
    """<enc>_inmain_<pool>.npy row-aligned with outputs/R1/features/index.parquet: first
    outputs/R1/features, else the first match anywhere under outputs/ (R2-E layer features)."""
    name = FEATURE_ALIASES[enc].format(pool=pool) if enc in FEATURE_ALIASES \
        else f"{enc}_inmain_{pool}.npy"
    cands = [R1 / "features" / name] + sorted((ROOT / "outputs").rglob(name))
    for c in cands:
        if c.exists() and np.load(c, mmap_mode="r").shape[0] == n_rows:
            return c
    return None


def find_projection(name: str) -> Path | None:
    """outputs/R2/projections/<name>, else the first match under outputs/R2 (R2-E)."""
    p = R2 / "projections" / name
    if p.exists():
        return p
    hits = sorted(R2.rglob(name))
    return hits[0] if hits else None


def retrieval_rows(cfg: dict, materials_list: np.ndarray, counts: np.ndarray,
                   index: pd.DataFrame, p0mod) -> dict:
    """Seq-level top-1 retrieval inside each fold's test materials for one config."""
    enc, pool, seed, method = cfg["enc"], cfg["pool"], cfg["seed"], cfg["method"]
    split = pd.read_parquet(R1 / "splits" / f"mat5fold_seed{seed}.parquet")
    src_feat = find_features(enc, pool, len(index))
    if src_feat is None:
        return {"status": "PENDING_NO_FEATURES", "source": f"{enc}_inmain_{pool}.npy"}
    feats = np.load(src_feat)
    x, lut = p0mod.item_features(feats, index, "seq")
    ids = np.array(sorted(lut), dtype=object)
    mats = M.material_of(ids)
    test = split[split.role == "test"].set_index("material_id").fold
    groups = test.loc[mats].to_numpy()
    xs = x[[lut[i] for i in ids]]
    if method == "P0":
        emb = xs
        src = f"features {src_feat.relative_to(ROOT)}"
    else:
        import torch
        emb = np.zeros((len(ids), 128))
        for k in FOLDS:
            pt = find_projection(f"{method}_{enc}_{pool}_seed{seed}_fold{k}.pt")
            if pt is None:
                return {"status": "PENDING_NO_PROJECTION",
                        "source": f"{method}_{enc}_{pool}_seed{seed}_fold{k}.pt"}
            w = torch.load(pt, map_location="cpu", weights_only=False)["weight"]
            w = w.detach().cpu().double().numpy()
            m = groups == k
            emb[m] = xs[m].astype(np.float32).astype(np.float64) @ w.T
        src = f"{pt.parent.relative_to(ROOT)}/*.pt; feats {src_feat.relative_to(ROOT)}"
    sens = np.array([i.split("/")[2] for i in ids])
    hits, nn = M.retrieval_top1(emb, mats, groups, return_nn=True)
    reps = M.bootstrap_rate(hits, mats, materials_list, counts)
    lo, hi = np.nanpercentile(reps, [2.5, 97.5])
    hits_x = M.retrieval_top1(emb, mats, groups, sensors=sens, cross_sensor=True)
    reps_x = M.bootstrap_rate(hits_x, mats, materials_list, counts)
    lo_x, hi_x = np.nanpercentile(reps_x, [2.5, 97.5])
    per_fold = {f"top1_fold{k}": float(hits[groups == k].mean()) for k in FOLDS}
    return {"status": "ok", "source": src, "n_queries": len(ids), "top1": float(hits.mean()),
            "top1_ci_low": float(lo), "top1_ci_high": float(hi),
            "chance": M.retrieval_chance(mats, groups),
            "nn_same_sensor_frac": float(np.mean(sens[nn] == sens)),
            "top1_cross_sensor_gallery": float(hits_x.mean()),
            "top1_cross_sensor_ci_low": float(lo_x), "top1_cross_sensor_ci_high": float(hi_x),
            **per_fold}


def verdicts(met: pd.DataFrame, sub: pd.DataFrame, comp: pd.DataFrame,
             con: pd.DataFrame) -> pd.DataFrame:
    import yaml
    hyp = yaml.safe_load((ROOT / "configs" / "hypotheses_rct_material_cosine_probe.yaml")
                         .read_text())
    rows = [{"hypothesis": "PC", "desc": hyp["PC"]["desc"], "config": "R1 force control",
             "quantity": "OOF R2", "value": 0.8014, "ci_low": np.nan, "ci_high": np.nan,
             "criterion": ">= 0.70", "verdict": "PASS", "note": hyp["PC"]["status"]}]

    def get_met(method, level):
        r = met[(met.method == method) & (met.enc == MAIN["enc"]) & (met.pool == MAIN["pool"])
                & (met.level == level) & (met.seed == MAIN["seed"]) & (met.status == "ok")]
        return None if r.empty else r.iloc[0]

    def get_sub(method, subset):
        r = sub[(sub.method == method) & (sub.enc == MAIN["enc"]) & (sub.pool == MAIN["pool"])
                & (sub.level == "seq") & (sub.seed == MAIN["seed"]) & (sub.subset == subset)]
        return None if r.empty else r.iloc[0]

    def get_con(method, a, b):
        r = con[(con.method == method) & (con.enc == MAIN["enc"]) & (con.pool == MAIN["pool"])
                & (con.seed == MAIN["seed"]) & (con.a == a) & (con.b == b)
                & (con.metric == "auroc")]
        return None if r.empty else r.iloc[0]

    cfg_main = f"{MAIN['enc']} {MAIN['pool']} seq seed0"
    r = get_met("P0", "seq")
    if r is None:
        rows.append({"hypothesis": "H1", "desc": hyp["H1"]["desc"], "verdict": "PENDING"})
    else:
        v = "PASS" if r.auroc_ci_low > 0.5 else ("FAIL" if r.auroc_ci_high <= 0.5
                                                   else "INCONCLUSIVE")
        rows.append({"hypothesis": "H1", "desc": hyp["H1"]["desc"], "config": f"P0 {cfg_main}",
                     "quantity": "AUROC", "value": r.auroc, "ci_low": r.auroc_ci_low,
                     "ci_high": r.auroc_ci_high, "criterion": "CI low > 0.5", "verdict": v,
                     "note": "FAIL if CI high <= 0.5; INCONCLUSIVE if CI contains 0.5"})
    c = comp[(comp.a == "P1supcon") & (comp.b == "P0") & (comp.enc == MAIN["enc"])
             & (comp.pool == MAIN["pool"]) & (comp.level == "seq") & (comp.seed == 0)
             & (comp.metric == "auroc")]
    p1 = get_met("P1supcon", "seq")
    if c.empty or p1 is None:
        rows.append({"hypothesis": "H2", "desc": hyp["H2"]["desc"], "verdict": "PENDING",
                     "note": "P1supcon sims not (all) present"})
        rows.append({"hypothesis": "H2_soft", "desc": "P1(SupCon) sparsh-dino-base seq AUROC >= 0.80 (report)",
                     "verdict": "PENDING"})
    else:
        c = c.iloc[0]
        v = "PASS" if c.diff_ci_low > 0 else ("FAIL" if c.diff_ci_high < 0 else "INCONCLUSIVE")
        rows.append({"hypothesis": "H2", "desc": hyp["H2"]["desc"],
                     "config": f"P1supcon - P0 {cfg_main}", "quantity": "AUROC paired diff",
                     "value": c["diff"], "ci_low": c.diff_ci_low, "ci_high": c.diff_ci_high,
                     "criterion": "diff CI low > 0", "verdict": v,
                     "note": f"P1supcon AUROC {c.value_a:.4f}, P0 AUROC {c.value_b:.4f}; "
                             "FAIL if CI high < 0"})
        rows.append({"hypothesis": "H2_soft", "desc": "P1(SupCon) sparsh-dino-base seq AUROC >= 0.80 (report)",
                     "config": f"P1supcon {cfg_main}", "quantity": "AUROC", "value": p1.auroc,
                     "ci_low": p1.auroc_ci_low, "ci_high": p1.auroc_ci_high,
                     "criterion": "AUROC >= 0.80 (soft, report only)",
                     "verdict": "REPORT_ONLY(met)" if p1.auroc >= 0.80
                     else "REPORT_ONLY(not met)"})
    for h, low_sub, high_sub in [("H3", "neg_same_category7", "neg_diff_category7"),
                                 ("H4", "pos_cross_sensor", "pos_same_sensor")]:
        a, b = get_sub("P1supcon", low_sub), get_sub("P1supcon", high_sub)
        cc = get_con("P1supcon", low_sub, high_sub)
        if a is None or b is None:
            rows.append({"hypothesis": h, "desc": hyp[h]["desc"], "verdict": "PENDING",
                         "note": "P1supcon sims not (all) present"})
            continue
        order_ok = a.auroc < b.auroc
        if order_ok and a.auroc_ci_low > 0.5:
            v = "PASS"
        elif (not order_ok) or a.auroc_ci_high <= 0.5:
            v = "FAIL"
        else:
            v = "INCONCLUSIVE"
        note = (f"{high_sub} AUROC {b.auroc:.4f} [{b.auroc_ci_low:.4f}, {b.auroc_ci_high:.4f}]; "
                f"point order {low_sub} < {high_sub}: {order_ok}")
        if cc is not None:
            note += (f"; paired diff {low_sub}-{high_sub} = {cc['diff']:.4f} "
                     f"[{cc.diff_ci_low:.4f}, {cc.diff_ci_high:.4f}] (info)")
        rows.append({"hypothesis": h, "desc": hyp[h]["desc"],
                     "config": f"P1supcon {cfg_main} subset {low_sub}",
                     "quantity": f"AUROC({low_sub})", "value": a.auroc,
                     "ci_low": a.auroc_ci_low, "ci_high": a.auroc_ci_high,
                     "criterion": f"AUROC({low_sub}) < AUROC({high_sub}) (point) and "
                                  f"CI low of AUROC({low_sub}) > 0.5",
                     "verdict": v, "note": note})
    s_, f_ = get_met("P1supcon", "seq"), get_met("P1supcon", "frame")
    cc = get_con("P1supcon", "seq", "frame")
    if s_ is None or f_ is None:
        rows.append({"hypothesis": "H5", "desc": hyp["H5"]["desc"], "verdict": "PENDING"})
    else:
        rows.append({"hypothesis": "H5", "desc": hyp["H5"]["desc"],
                     "config": f"P1supcon {MAIN['enc']} {MAIN['pool']} seed0",
                     "quantity": "AUROC seq - frame",
                     "value": s_.auroc - f_.auroc,
                     "ci_low": np.nan if cc is None else cc.diff_ci_low,
                     "ci_high": np.nan if cc is None else cc.diff_ci_high,
                     "criterion": "seq AUROC >= frame AUROC (report only)",
                     "verdict": "REPORT_ONLY(seq>=frame)" if s_.auroc >= f_.auroc
                     else "REPORT_ONLY(seq<frame)",
                     "note": f"seq {s_.auroc:.4f}, frame {f_.auroc:.4f}"})
    cols = ["hypothesis", "desc", "config", "quantity", "value", "ci_low", "ci_high",
            "criterion", "verdict", "note"]
    return pd.DataFrame(rows).reindex(columns=cols)


def ci_cols(point: np.ndarray, reps: np.ndarray) -> dict:
    lo, hi = M.percentile_ci(reps)
    out = {}
    for i, m in enumerate(M.METRIC_NAMES):
        out[m] = point[i]
        out[f"{m}_ci_low"] = lo[i]
        out[f"{m}_ci_high"] = hi[i]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    configs, unknown = scan()
    chash = code_hash()
    complete, status = [], {}
    for key, files in sorted(configs.items()):
        cfg = dict(zip(KEY_COLS, key, strict=True))
        if sorted(files) == FOLDS:
            complete.append((cfg, files))
            status[stem(cfg)] = "ok"
        else:
            status[stem(cfg)] = f"incomplete folds={sorted(files)}"
    complete.sort(key=lambda t: -sum(p.stat().st_size for p in t[1].values()))
    print(f"{len(complete)} complete configs, {len(configs) - len(complete)} incomplete; "
          f"unknown files: {unknown}", flush=True)
    results = Parallel(n_jobs=args.jobs, backend="loky", verbose=5)(
        delayed(evaluate_config)(cfg, files, chash, not args.no_cache) for cfg, files in complete)
    res_by = {stem(cfg): (cfg, r) for (cfg, _), r in zip(complete, results, strict=True)}
    order = sorted(res_by, key=lambda s: (METHODS.index(res_by[s][0]["method"]),
                                          res_by[s][0]["enc"], res_by[s][0]["pool"],
                                          res_by[s][0]["level"], res_by[s][0]["seed"]))

    met_rows, sub_rows, pf_rows = [], [], []
    for s in order:
        cfg, r = res_by[s]
        n = r["n_all"]
        met_rows.append({**cfg, "status": "ok", "n_pairs": int(n[0]), "n_pos": int(n[1]),
                         "n_neg": int(n[2]), "n_materials": len(r["materials"]),
                         "n_boot": int(r["n_boot"]),
                         **ci_cols(r["point_all"], r["reps_all"]),
                         "best_threshold": float(r["best_thr"]),
                         "r1_pairs_check": str(r["r1_check"])})
        for sub in SUBSETS[1:]:
            n = r[f"n_{sub}"]
            sub_rows.append({**cfg, "subset": sub, "n_pairs": int(n[0]), "n_pos": int(n[1]),
                             "n_neg": int(n[2]), **ci_cols(r[f"point_{sub}"], r[f"reps_{sub}"])})
        for k, row in enumerate(r["per_fold"]):
            pf_rows.append({**cfg, "fold": k,
                            **dict(zip(M.METRIC_NAMES, row[:len(M.METRIC_NAMES)], strict=True)),
                            "n_pairs": int(row[-2]), "n_pos": int(row[-1])})
    for key, files in sorted(configs.items()):
        cfg = dict(zip(KEY_COLS, key, strict=True))
        if status[stem(cfg)] != "ok":
            met_rows.append({**cfg, "status": status[stem(cfg)]})
    met = pd.DataFrame(met_rows)
    sub = pd.DataFrame(sub_rows)
    met.to_csv(R2 / "metrics.csv", index=False)
    sub.to_csv(R2 / "subset_metrics.csv", index=False)
    pd.DataFrame(pf_rows).to_csv(R2 / "metrics_per_fold.csv", index=False)

    mi = {m: i for i, m in enumerate(M.METRIC_NAMES)}

    def diff_rows(ra, rb, sub_a, sub_b, base: dict) -> list[dict]:
        out = []
        for m in DIFF_METRICS:
            i = mi[m]
            d = ra[f"reps_{sub_a}"][:, i] - rb[f"reps_{sub_b}"][:, i]
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            va, vb = ra[f"point_{sub_a}"][i], rb[f"point_{sub_b}"][i]
            out.append({**base, "metric": m, "value_a": va, "value_b": vb, "diff": va - vb,
                        "diff_ci_low": lo, "diff_ci_high": hi,
                        "p_boot_diff_le_0": float(np.mean(d <= 0))})
        return out

    comp_rows = []
    for s in order:
        cfg, _ = res_by[s]
        for a, b in COMPARISONS:
            if cfg["method"] != a:
                continue
            sb = stem({**cfg, "method": b})
            if sb not in res_by:
                continue
            ra, rb = res_by[s][1], res_by[sb][1]
            if str(ra["pairs_hash"]) != str(rb["pairs_hash"]):
                raise ValueError(f"{s} vs {sb}: different pair sets, cannot pair")
            base = {k: cfg[k] for k in ["enc", "pool", "level", "seed"]} | {"a": a, "b": b}
            comp_rows += diff_rows(ra, rb, "all", "all", base)
    comp = pd.DataFrame(comp_rows, columns=["enc", "pool", "level", "seed", "a", "b", "metric",
                                            "value_a", "value_b", "diff", "diff_ci_low",
                                            "diff_ci_high", "p_boot_diff_le_0"])
    comp.to_csv(R2 / "paired_comparisons.csv", index=False)

    con_rows = []
    for s in order:
        cfg, r = res_by[s]
        base = {k: cfg[k] for k in ["method", "enc", "pool", "seed"]}
        for a, b in SUBSET_CONTRASTS:
            con_rows += diff_rows(r, r, a, b, base | {"level": cfg["level"], "a": a, "b": b})
        if cfg["level"] == "seq":
            sf = stem({**cfg, "level": "frame"})
            if sf in res_by:
                rf = res_by[sf][1]
                if not np.array_equal(r["materials"], rf["materials"]):
                    raise ValueError("seq/frame material lists differ")
                con_rows += diff_rows(r, rf, "all", "all",
                                      base | {"level": "seq-frame", "a": "seq", "b": "frame"})
    con = pd.DataFrame(con_rows, columns=["method", "enc", "pool", "seed", "level", "a", "b",
                                          "metric", "value_a", "value_b", "diff", "diff_ci_low",
                                          "diff_ci_high", "p_boot_diff_le_0"])
    con.to_csv(R2 / "subset_contrasts.csv", index=False)

    index = pd.read_parquet(R1 / "features" / "index.parquet")
    p0mod = _load_p0_helpers()
    ret_rows = []
    for s in order:
        cfg, r = res_by[s]
        if cfg["level"] != "seq":
            continue
        counts = M.boot_counts(len(r["materials"]))
        rr = retrieval_rows(cfg, np.asarray(r["materials"]), counts, index, p0mod)
        ret_rows.append({**{k: cfg[k] for k in ["method", "enc", "pool", "seed"]}, **rr})
    pd.DataFrame(ret_rows).to_csv(R2 / "retrieval.csv", index=False)

    ver = verdicts(met, sub, comp, con)
    ver.to_csv(R2 / "hypotheses_verdict.csv", index=False)

    n_p1_seed0 = sum(1 for k, f in configs.items() if k[0] != "P0" and k[4] == 0
                     for _ in f)
    meta = {"seconds": time.time() - t0, "n_sims_files": sum(len(f) for f in configs.values()),
            "n_P1_seed0_files": n_p1_seed0, "P1_DONE_exists": (R2 / "P1_DONE").exists(),
            "config_status": status, "unknown_files": unknown, "code_hash": chash,
            "from_cache": {s: bool(res_by[s][1]["from_cache"]) for s in order},
            "compute_seconds": {s: float(res_by[s][1]["seconds"]) for s in order},
            "bootstrap": {"n_boot": M.N_BOOT, "seed": M.BOOT_SEED,
                          "definition": "materials resampled with replacement; pair weight = "
                                        "c[mat_a] * c[mat_b]; percentile 95% CI"}}
    (R2 / "eval_meta.json").write_text(json.dumps(meta, indent=1))
    print(ver.to_string())
    print(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
