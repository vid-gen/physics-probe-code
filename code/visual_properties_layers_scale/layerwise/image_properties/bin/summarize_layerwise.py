"""Aggregate the layerwise ABO mass / PACO material results (paper_runs_20261106_layerwise).

writes  T2/results/H_layerwise_long.csv           (model, task, key, layer, depth_pct, readout, set, protocol, metric, value)
        T2/results/<task>/<model>/layerwise.json   (every layer, every number, selections)
        T2/results/H_best.csv                      (val-selected layer per model x task x readout + test numbers)
usage: python summarize_H.py
"""
import os
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("DATA_ROOT", ""))
T2 = Path(os.environ.get("OUTPUT_ROOT", "")) / "paper_runs_20261106_layerwise"
sys.path.insert(0, str(Path(os.environ.get("PROBE_REPO", "")) / "src"))
from mass_probe.v2_fair.readout.config import S2_UU_FOLDS

MODELS = ["dinov3_vitl16", "vjepa21_vitl", "qwen3vl_8b_vis", "ltx25_22b", "vggt_1b", "cosmos25_2b"]
NICE = {"dinov3_vitl16": "DINOv3-L", "vjepa21_vitl": "V-JEPA2.1-L", "qwen3vl_8b_vis": "Qwen3-VL-8B (vision)",
        "ltx25_22b": "LTX-2.5", "vggt_1b": "VGGT-1B", "cosmos25_2b": "Cosmos-Predict2.5-2B (post-trained)"}
NLAY = {"dinov3_vitl16": 24, "vjepa21_vitl": 24, "qwen3vl_8b_vis": 27, "ltx25_22b": 48, "vggt_1b": 24, "cosmos25_2b": 28}
UU = tuple(S2_UU_FOLDS["paco"]) if isinstance(S2_UU_FOLDS, dict) else tuple(S2_UU_FOLDS)
SPL = ("S1", "S2_f0", "S2_f1", "S2_f2", "S2_f3", "S3")


def layer_of(key):
    if key.startswith("enc"):
        return 0
    return int(re.match(r"L(\d+)", key).group(1))


def keys_of(m, task):
    for line in (Path(os.environ.get("VPLS_CODE", "")) / "layerwise/image_properties/keys.txt").read_text().splitlines():
        a = line.split()
        if a[0] == m:
            return a[1].split(",") if task == "abo_mass" else a[2].split(",")


def mass(m, rows):
    R = T2 / f"results/abo_mass/{m}"
    out = {"model": m, "task": "abo_mass", "metric": "MAE_log2 (lower better)", "layers": {}}
    cf = R / f"ridge/mass136/{m}/candidates.csv"
    if cf.is_file():
        c = pd.read_csv(cf).set_index("key")
        out["ridge_selected"] = json.loads((R / f"ridge/mass136/{m}/selected.json").read_text())["selected_key"]
        for k, r in c.iterrows():
            e = out["layers"].setdefault(k, {})
            e["ridge"] = {"val": r["val_mae_log2"], "test_random": r["report_in_domain_test_mae_log2"],
                          "test_loco": r["report_loco_mae_log2"], "alpha_in_domain": r["in_domain_alpha"]}
    for k in keys_of(m, "abo_mass"):
        for sub, tag in (("mlp", "mlp"), ("mlp_full", "mlp_full")):
            f = R / f"{sub}/{k}/metrics.json"
            if f.is_file():
                j = json.loads(f.read_text())
                e = out["layers"].setdefault(k, {}).setdefault("mlp", {})
                if sub == "mlp":
                    e["val"] = j["val_mae_log2_in_domain"]
                    e["test_random"] = j["in_domain_test"]["mae_log2"]
                else:
                    e["test_loco"] = j["loco"]["mae_log2"]
                    e["val_full_run"] = j["val_mae_log2_in_domain"]
                    e["test_random_full_run"] = j["in_domain_test"]["mae_log2"]
    bf = R / "mlp_best_layer.json"
    if bf.is_file():
        out["mlp_selected"] = json.loads(bf.read_text())["best_key"]
    for k, e in out["layers"].items():
        for ro, d in e.items():
            for met, setn, prot in (("val", "val", "random"), ("test_random", "test", "random"), ("test_loco", "test", "loco")):
                if met in d and d[met] is not None and not (isinstance(d[met], float) and np.isnan(d[met])):
                    rows.append(dict(model=m, task="abo_mass", key=k, layer=layer_of(k), depth_pct=100 * layer_of(k) / NLAY[m],
                                     readout=ro, set=setn, protocol=prot, metric="mae_log2", value=float(d[met])))
    return out


def unit_metrics(d):
    """MLP R4 unit dir -> (val_bacc, test rows)."""
    mt = pd.read_csv(d / "metrics.csv")
    mt = mt[mt["group"] == "all"]
    return mt


def paco(m, rows):
    R = T2 / f"results/paco_material/{m}"
    out = {"model": m, "task": "paco_material", "metric": "balanced accuracy (higher better)", "layers": {}}
    fd = R / f"frozen/material/paco/{m}"
    if (fd / "metrics_R3_allkeys.csv").is_file():
        sel = json.loads((fd / "selected.json").read_text())
        out["lda_selected"] = sel["selected_key"]
        out["frozen_pair_set_differs"] = json.loads((fd / "summary.json").read_text()).get("pair_set_differs") \
            if (fd / "summary.json").is_file() else None
        cand = pd.read_csv(fd / "candidates.csv").set_index("key")
        a = pd.read_csv(fd / "metrics_R3_allkeys.csv")
        a = a[a["group"] == "all"]
        for k, g in a.groupby("key"):
            s1 = g[g["split_name"] == "S1"]["bacc"]
            uu = g[(g["split_name"].str.startswith("S2")) & (g["test_kind"] == "unseen_unseen") & (g["fold"].isin(UU))]["bacc"]
            s3 = g[g["split_name"] == "S3"]["bacc"]
            out["layers"].setdefault(k, {})["lda"] = {
                "val_S2_mean": float(cand.loc[k, "val_bacc_R3_S2_mean"]), "val_S1": float(cand.loc[k, "val_bacc_R3_S1"]),
                "test_seen_S1": float(s1.iloc[0]), "test_unseen_S2uu": float(uu.mean()) if len(uu) == len(UU) else None,
                "test_S3": float(s3.iloc[0]) if len(s3) else None}
        mt = pd.read_csv(fd / "metrics.csv")
        mt = mt[mt["group"] == "all"]
        fin = {}
        for ro in ("R0", "R1", "R3"):
            g = mt[mt["readout"] == ro]
            uu = g[(g["split_name"].str.startswith("S2")) & (g["test_kind"] == "unseen_unseen") & (g["fold"].isin(UU))]["bacc"]
            fin[ro] = {"test_seen_S1": float(g[g["split_name"] == "S1"]["bacc"].iloc[0]),
                       "test_unseen_S2uu": float(uu.mean()) if len(uu) == len(UU) else None}
        out["frozen_selected_R0_R1_R3"] = fin
    for k in keys_of(m, "paco_material"):
        kd = R / f"mlp/{k}"
        if not all((kd / s / "DONE").is_file() for s in SPL):
            continue
        val = {}
        tst = {}
        for s in SPL:
            mt = unit_metrics(kd / s)
            val[s] = float(mt["val_bacc"].iloc[0])
            if s == "S1":
                tst["test_seen_S1"] = float(mt["bacc"].iloc[0])
            elif s == "S3":
                tst["test_S3"] = float(mt["bacc"].iloc[0])
            elif int(s[-1]) in UU:
                tst.setdefault("_uu", []).append(float(mt[mt["test_kind"] == "unseen_unseen"]["bacc"].iloc[0]))
        e = {"val_S2_mean": float(np.mean([val[f"S2_f{i}"] for i in range(4)])), "val_S1": val["S1"],
             "test_seen_S1": tst["test_seen_S1"], "test_unseen_S2uu": float(np.mean(tst["_uu"])), "test_S3": tst.get("test_S3")}
        out["layers"].setdefault(k, {})["mlp"] = e
    mk = [(k, e["mlp"]) for k, e in out["layers"].items() if "mlp" in e]
    if mk:
        mk.sort(key=lambda t: (-t[1]["val_S2_mean"], -t[1]["val_S1"], layer_of(t[0])))
        out["mlp_selected"] = mk[0][0]
        mk1 = sorted(mk, key=lambda t: (-t[1]["val_S1"], layer_of(t[0])))
        out["mlp_selected_by_S1_val"] = mk1[0][0]
    for k, e in out["layers"].items():
        for ro, d in e.items():
            for met, setn, prot in (("val_S2_mean", "val", "S2_mean"), ("val_S1", "val", "S1"),
                                    ("test_seen_S1", "test", "seen_S1"), ("test_unseen_S2uu", "test", "unseen_S2uu"),
                                    ("test_S3", "test", "S3")):
                if d.get(met) is not None:
                    rows.append(dict(model=m, task="paco_material", key=k, layer=layer_of(k), depth_pct=100 * layer_of(k) / NLAY[m],
                                     readout=ro, set=setn, protocol=prot, metric="bacc", value=float(d[met])))
    return out


def main():
    rows, best = [], []
    for m in MODELS:
        for fn, task in ((mass, "abo_mass"), (paco, "paco_material")):
            o = fn(m, rows)
            d = T2 / f"results/{task}/{m}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "layerwise.json").write_text(json.dumps(o, indent=1, default=float))
            for ro, sk in (("ridge", "ridge_selected"), ("mlp", "mlp_selected"), ("lda", "lda_selected")):
                k = o.get(sk)
                if k and k in o["layers"] and ro in o["layers"][k]:
                    r = {"model": m, "task": task, "readout": ro, "selected_key": k, "layer": layer_of(k),
                         "n_layers": NLAY[m], "depth_pct": round(100 * layer_of(k) / NLAY[m], 1)}
                    r.update({kk: vv for kk, vv in o["layers"][k][ro].items()})
                    best.append(r)
    pd.DataFrame(rows).to_csv(T2 / "results/H_layerwise_long.csv", index=False)
    pd.DataFrame(best).to_csv(T2 / "results/H_best.csv", index=False)
    print(pd.DataFrame(best).to_string(max_colwidth=14))


if __name__ == "__main__":
    main()
