#!/usr/bin/env python
"""Supplementary tables WITH LTX-2.5 ranked (main boards / release dirs untouched).  Output: RES/supp_tables/.

A. Unified candidate-layer protocol (v2_fair): the frozen summary.mass_leaderboard / material_leaderboard / render_* run on a
   symlink results root = frozen v_next rows (minus the old LTX-2.5 and MiniMax-H3 material rows) + the new LTX-2.5 rows.
   PACO test pairs of the new LTX row are identical to the main board (checked by the frozen code itself).  ABO material is
   context only (old LTX / H3 ABO material rows left out: not part of this re-run).  The ">= 4 hard patches" sensitivity
   table: original rule, no fallback; LTX keeps its own (smaller) pair set and is listed unranked (frozen naflex rule).
B. Neural-network readout on the candidate-layer selected key (PACO material MLP; ABO mass MLP): ranking over the rows that
   exist on disk with the same test pairs / samples.
C. Layerwise (all blocks, validation-selected layer): paper_runs_20261106_layerwise H_best rows, LTX replaced by the new run.
"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(os.environ["DATA_ROOT"])
sys.path.insert(0, str(Path(os.environ["PROBE_REPO"]) / "src"))
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
os.environ.setdefault("MASS_PROBE_ROOT", str(ROOT))
from mass_probe.v2_fair.paper_models import PROPERTY_MODELS
import compare as K
RES = K.RES; OUT = RES / "supp_tables"; OUT.mkdir(parents=True, exist_ok=True)
VN = K.V
SKIP = {"ltx25_22b", "minimax_h3"}
LAYER_MODELS = {"dinov3_vitl16", "vjepa21_vitl", "qwen3vl_8b_vis", "vggt_1b", "cosmos25_2b", "ltx25_22b"}


def property_directories(root: Path, *, keyed: bool = False):
    """Find paper models in a result tree, including mass runs named model__layer."""
    for directory in sorted(root.iterdir()):
        model = directory.name.split("__", 1)[0] if keyed else directory.name
        if directory.is_dir() and model in PROPERTY_MODELS:
            yield directory


def link(dst: Path, src: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src)


def build_root():
    R = OUT / "results_v2_fair"
    for sub in ("mass136", "material/abo", "material/paco", "valid4/material/abo", "valid4/material/paco"):
        for p in property_directories(VN / sub):
            if p.name in SKIP and not (sub == "mass136" and p.name == "minimax_h3"):
                continue
            link(R / sub / p.name, p.resolve())
    link(R / "mass136/ltx25_22b", RES / "v2f_mass/mass136/ltx25_22b")
    link(R / "material/paco/ltx25_22b", RES / "v2f_paco_full/material/paco/ltx25_22b")
    link(R / "valid4/material/paco/ltx25_22b", RES / "v2f_paco_valid4/material/paco/ltx25_22b")
    return R


def part_a(R):
    from mass_probe.v2_fair.readout import summary as SM
    import mass_probe.v2_fair.readout.config as CFG
    note = ["[Supplementary table, not the main board] LTX-2.5 uses the results of this re-run (PACO uses the same test pairs as the main board; the 9,287 instances without any qualifying patch use the patch(es) with the highest coverage instead);",
            "MiniMax-H3 PACO / ABO material rows and the LTX-2.5 ABO material rows are not in this table (not part of this LTX re-run; MiniMax-H3 is re-run separately)."]
    mass = SM.mass_leaderboard(R); abo = SM.material_leaderboard(R, "abo"); paco = SM.material_leaderboard(R, "paco")
    mass.to_csv(OUT / "A_leaderboard_mass_with_ltx.csv", index=False)
    paco.to_csv(OUT / "A_leaderboard_material_paco_with_ltx.csv", index=False)
    abo.to_csv(OUT / "A_leaderboard_material_abo_context.csv", index=False)
    (OUT / "A_mass_table_with_ltx.txt").write_text("\n".join(note + SM.render_mass(mass)) + "\n", encoding="utf-8")
    (OUT / "A_material_table_with_ltx.txt").write_text("\n".join(note + SM.render_material(abo, paco, 1)) + "\n", encoding="utf-8")
    CFG.MATERIAL_UNRANKED_DEFAULT = frozenset(CFG.MATERIAL_UNRANKED_DEFAULT | {"ltx25_22b"})
    v4 = R / "valid4"
    abo4 = SM.material_leaderboard(v4, "abo"); paco4 = SM.material_leaderboard(v4, "paco")
    paco4.to_csv(OUT / "A_leaderboard_material_paco_valid4_with_ltx.csv", index=False)
    v4n = json.loads((RES / "compare/paco_v2f_valid4.json").read_text()) if (RES / "compare/paco_v2f_valid4.json").is_file() else {}
    foot = ["Footnote: this table requires every instance to have at least 4 patches covered more than half by the mask; the rule is applied as is, without fallback. LTX-2.5 has one patch per 32 pixels; "
            f"beyond the shared drop set, {v4n.get('n_extra_dropped_own_invalid', '?')} more instances fail it, so {v4n.get('n_instances', {}).get('ltx', '?')} instances are actually used"
            f" (DINOv3/MAE etc.: {v4n.get('n_instances', {}).get('dinov3_mae', '?')}), unseen-material test pairs "
            f"{(v4n.get('pairs', {}).get('ltx_new') or {}).get('n_pairs', '?')} (test pairs of all splits; main-board rows are in the table), therefore it is not ranked."]
    (OUT / "A_material_table_valid4_with_ltx.txt").write_text(
        "\n".join(note + SM.render_material(abo4, paco4, 4, "data/manifests/material_invalid_union_v2_valid4.json") + foot) + "\n",
        encoding="utf-8")
    return {"mass_rows": len(mass), "paco_rows": len(paco), "paco_valid4_rows": len(paco4)}


def part_b():
    rows = []
    ref = None
    def add(name, metrics_csv_list, pred_list, source):
        met = pd.concat([pd.read_csv(f) for f in metrics_csv_list], ignore_index=True)
        s = K.material_summary(met, "R4")
        sig = K._pairs_multi(pred_list)["pair_records"] if pred_list else None
        rows.append({"model": name, "source": source, "seen_S1_bacc": s["seen_S1"], "unseen_S2uu_bacc": s["unseen_S2uu_mean"],
                     "same_category_S3_bacc": s["same_category_S3"], "pair_records": sig})
    rel = ROOT / "release_image_encoders/material_mlp/mlp/paco"
    for d in property_directories(rel):
        sp = sorted(d.glob("S*/metrics.csv"))
        if sp:
            add(d.name, sp, sorted(d.glob("S*/predictions.parquet")), "release_image_encoders/material_mlp (last layer)")
    a = K.T1 / "A_material_mlp/paco"
    have = {r["model"] for r in rows}
    for d in property_directories(a):
        if d.name in have or d.name == "ltx25_22b":
            continue
        sf = K.T1 / f"A_v2f/material/paco/{d.name}/selected.json"
        selk = json.loads(sf.read_text())["selected_key"] if sf.is_file() else None
        for kd in sorted(p for p in d.iterdir() if p.is_dir()):
            if selk is not None and kd.name != selk:
                continue
            sp = sorted(kd.glob("S*/metrics.csv"))
            if sp:
                add(f"{d.name}@{kd.name}", sp, sorted(kd.glob("S*/predictions.parquet")), "baseline_runs A_material_mlp (candidate layer selected on validation)" if selk else "baseline_runs A_material_mlp (no layer-selection record found, all layers listed)")
    nb = RES / "mlp_v2f_paco_full/results/paco_material/ltx25_22b/mlp"
    for kd in (sorted(p for p in nb.iterdir() if p.is_dir()) if nb.is_dir() else []):
        add(f"ltx25_22b@{kd.name} (this run)", sorted(kd.glob("S*/metrics.csv")), sorted(kd.glob("S*/predictions.parquet")), "this run")
    df = pd.DataFrame(rows)
    ref = df.loc[df.model.str.startswith("dinov3_vitl16"), "pair_records"].iloc[0]
    df["same_pairs_as_main_board"] = df["pair_records"].map(lambda records: records == ref)
    m = df["same_pairs_as_main_board"]
    df.loc[m, "rank_unseen"] = df.loc[m, "unseen_S2uu_bacc"].rank(ascending=False, method="min")
    df.loc[m, "rank_seen"] = df.loc[m, "seen_S1_bacc"].rank(ascending=False, method="min")
    df.sort_values(["same_pairs_as_main_board", "unseen_S2uu_bacc"], ascending=[False, False]).to_csv(OUT / "B_paco_material_mlp_ranking.csv", index=False)
    mr = []
    for d in property_directories(K.T1 / "A_mass_mlp", keyed=True):
        if d.name.startswith("ltx25_22b") or not (d / "a_summary.json").is_file():
            continue
        j = json.loads((d / "a_summary.json").read_text()); mr.append({"model": d.name, "source": "baseline_runs A_mass_mlp", **{k: j[k] for k in ("mlp_best_in_domain_mae_log2", "mlp_best_loco_mae_log2")}})
    for d in sorted((RES / "mlp_mass_v1").glob("ltx25_22b__*")):
        j = json.loads((d / "a_summary.json").read_text()); mr.append({"model": d.name + " (this run)", "source": "this run", **{k: j[k] for k in ("mlp_best_in_domain_mae_log2", "mlp_best_loco_mae_log2")}})
    md = pd.DataFrame(mr)
    md["rank_loco"] = md["mlp_best_loco_mae_log2"].rank(method="min"); md["rank_random"] = md["mlp_best_in_domain_mae_log2"].rank(method="min")
    md.sort_values("mlp_best_loco_mae_log2").to_csv(OUT / "B_abo_mass_mlp_ranking.csv", index=False)
    return {"paco_mlp_rows": len(df), "mass_mlp_rows": len(md)}


def part_c():
    hb = pd.read_csv(ROOT / "paper_runs_20261106_layerwise/results/H_best.csv")
    hb = hb[hb.model.isin(LAYER_MODELS - {"ltx25_22b"})].assign(source="paper_runs_20261106_layerwise")
    new = []
    for name, task in (("lw_mass", "abo_mass"), ("lw_paco_full", "paco_material")):
        f = RES / name / f"results/{task}/ltx25_22b/layerwise.json"
        if not f.is_file():
            continue
        o = json.loads(f.read_text())
        for ro, sk in (("ridge", "ridge_selected"), ("mlp", "mlp_selected"), ("lda", "lda_selected")):
            k = o.get(sk)
            if k and k in o["layers"] and ro in o["layers"][k]:
                new.append({"model": "ltx25_22b (this run)", "task": task, "readout": ro, "selected_key": k, **o["layers"][k][ro], "source": "this run"})
    df = pd.concat([hb, pd.DataFrame(new)], ignore_index=True)
    out = []
    for (t, ro), g in df.groupby(["task", "readout"]):
        g = g.copy()
        if t == "abo_mass":
            g["rank_test_random"] = g["test_random"].rank(method="min")
        else:
            g["rank_test_seen_S1"] = g["test_seen_S1"].rank(ascending=False, method="min")
            g["rank_test_unseen_S2uu"] = g["test_unseen_S2uu"].rank(ascending=False, method="min")
        out.append(g)
    pd.concat(out).to_csv(OUT / "C_layerwise_ranking.csv", index=False)
    return {"layerwise_rows": int(len(df))}


if __name__ == "__main__":
    info = {}
    R = build_root()
    for fn in (part_a, part_b, part_c):
        try:
            info[fn.__name__] = fn(R) if fn is part_a else fn()
        except Exception as e:
            import traceback; traceback.print_exc(); info[fn.__name__] = {"error": repr(e)}
    (OUT / "supp_info.json").write_text(json.dumps(info, indent=1, default=str))
    print(json.dumps(info, default=str))
    sys.exit(1 if any("error" in v for v in info.values()) else 0)
