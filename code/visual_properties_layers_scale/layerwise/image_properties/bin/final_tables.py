"""Final deliverables of paper_runs_20261106_layerwise (CPU only).

inputs : results/H_layerwise_long.csv + results/{abo_mass,paco_material}/<m>/layerwise.json (summarize_H.py),
         results/genesis_friction/{layerwise_friction.csv,single_cell.csv,scale/scale_table.csv},
         results/abo_spins*/ (turntable protocol), previous-round tables (paper_runs_20261105/results/video_encoders_single_image).
outputs: results/layerwise_all.csv, results/fig_layerwise_*.{pdf,png}, results/summary.txt,
         results/supplementary_tables_20261106/{T1..T4 csv+md, supplementary_tables_20261106.xlsx, README.txt}
"""
import os
import json
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("DATA_ROOT", ""))
T = Path(os.environ.get("OUTPUT_ROOT", "")) / "paper_runs_20261105"
T2 = Path(os.environ.get("OUTPUT_ROOT", "")) / "paper_runs_20261106_layerwise"
R = T2 / "results"
SUP = R / "supplementary_tables_20261106"
SUP.mkdir(parents=True, exist_ok=True)
MODELS = ["dinov3_vitl16", "vjepa21_vitl", "qwen3vl_8b_vis", "ltx25_22b", "vggt_1b", "cosmos25_2b"]
NICE = {"dinov3_vitl16": "DINOv3-L", "vjepa21_vitl": "V-JEPA 2.1-L", "qwen3vl_8b_vis": "Qwen3-VL-8B vision tower (before merger)",
        "ltx25_22b": "LTX-2.5", "vggt_1b": "VGGT-1B", "cosmos25_2b": "Cosmos-Predict2.5-2B (post-trained)"}
NICE_EN = {"dinov3_vitl16": "DINOv3-L", "vjepa21_vitl": "V-JEPA 2.1-L", "qwen3vl_8b_vis": "Qwen3-VL-8B vision tower",
           "ltx25_22b": "LTX-2.5", "vggt_1b": "VGGT-1B", "cosmos25_2b": "Cosmos-Predict2.5-2B"}
NLAY = {"dinov3_vitl16": 24, "vjepa21_vitl": 24, "qwen3vl_8b_vis": 27, "ltx25_22b": 48, "vggt_1b": 24, "cosmos25_2b": 28}
SC_NAME = {"dinov3_vitl16": "DINOv3-L", "vjepa21_vitl": "V-JEPA 2.1-L", "qwen3vl_8b_vis": "Qwen3-VL-8B vis",
           "ltx25_22b": "LTX-2.5", "vggt_1b": "VGGT-1B", "cosmos25_2b": "Cosmos-P2.5-2B post"}
PREV_MASS = {"dinov3_vitl16": ("L24", 0.716, 0.575, 1.266, 1.201), "vjepa21_vitl": ("L24", 0.839, 0.574, 1.588, 1.472),
             "qwen3vl_8b_vis": ("L27", 0.774, 0.583, 1.370, 1.271), "ltx25_22b": ("L29_s0.420", 1.213, 0.823, 1.942, 1.812),
             "vggt_1b": ("enc", 0.834, 0.592, 1.672, 1.458), "cosmos25_2b": ("L14_s0.255", 1.229, 0.767, 2.114, 1.865)}
PREV_PACO = {"dinov3_vitl16": (0.834, 0.878, 0.691, 0.677), "vjepa21_vitl": (0.788, 0.852, 0.655, 0.623),
             "qwen3vl_8b_vis": (0.821, 0.860, 0.625, 0.621), "ltx25_22b": (0.543, 0.747, 0.518, 0.608),
             "vggt_1b": (0.799, 0.867, 0.690, 0.628), "cosmos25_2b": (0.648, 0.777, 0.601, 0.621)}
DRAFT = {"dinov3_vitl16": ("0.716", "0.575", "0.834", "0.878", "—", "—", "0.921", "0.916"),
         "vjepa21_vitl": ("0.635", "—", "0.696*", "—", "0.993", "0.933", "0.977", "0.920"),
         "qwen3vl_8b_vis": ("0.546", "—", "0.677*", "—", "0.990", "0.970", "0.950", "0.945"),
         "ltx25_22b": ("1.213", "0.823", "0.543", "0.747", "1.000", "—", "0.998", "—"),
         "vggt_1b": ("0.834", "0.592", "0.799", "0.867", "0.995", "—", "0.937", "—"),
         "cosmos25_2b": ("1.229", "0.767", "0.648", "0.777", "1.000", "—", "0.996", "—")}


def layer_of(k):
    return 0 if k.startswith("enc") else int(k.split("_")[0][1:])


def layerwise_all():
    h = pd.read_csv(R / "H_layerwise_long.csv")
    h["target"] = np.where(h["task"] == "abo_mass", "log2_mass", "same_material_pair")
    h["n_layers"] = h["model"].map(NLAY)
    h["seed"] = np.where(h["readout"] == "mlp", "ens3", "-")
    h["split_note"] = np.where(h["task"] == "abo_mass", "ABO mass136 2049 imgs; random=in-domain hash split (test 216); "
                               "loco=49 held-out categories (2045 imgs)", "PACO 41249 instances; S1 seen / S2 unseen folds / S3")
    g = pd.read_csv(R / "genesis_friction/layerwise_friction.csv")
    g = g[g["model"].isin(MODELS)]
    rows = []
    for setn in ("val", "test"):
        x = g.copy()
        x["set"] = setn
        x["value"] = x[setn]
        rows.append(x)
    g = pd.concat(rows, ignore_index=True)
    g = pd.DataFrame({"model": g["model"], "task": "genesis_friction", "target": g["target"], "key": g["axis"],
                      "layer": g["layer"], "n_layers": g["model"].map(NLAY), "depth_pct": 100 * g["rel_depth"],
                      "readout": g["readout"], "set": g["set"], "protocol": "3 splits (seeds 91801-3)", "seed": g["seed"],
                      "metric": g["metric"], "value": g["value"], "hparams": g["hparams"],
                      "split_note": "Genesis friction batch 128 videos, each split 64/32/32 (train/val/test)"})
    cols = ["model", "task", "target", "key", "layer", "n_layers", "depth_pct", "readout", "set", "protocol", "seed",
            "metric", "value", "split_note"]
    out = pd.concat([h[cols], g[cols + ["hparams"]]], ignore_index=True)
    out["layer_numbering"] = "1-based block index (0 = VGGT patch-encoder output 'enc')"
    out.to_csv(R / "layerwise_all.csv", index=False)
    return out


COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
MK = ["o", "s", "^", "D", "v", "P"]


def figures(la):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b",
                         "xtick.color": "#52514e", "ytick.color": "#52514e"})
    panels = [("abo_mass", "log2_mass", "test", "random", "ABO mass: test MAE (log2 kg), random split  (lower is better)"),
              ("paco_material", "same_material_pair", "test", "seen_S1", "PACO material: test balanced acc., seen materials"),
              ("genesis_friction", "speed_mean", "test", None, "Genesis friction: mean speed, test R² (3-split mean)"),
              ("genesis_friction", "friction", "test", None, "Genesis friction: friction μ, test R² (3-split mean)")]
    best = pd.read_csv(R / "H_best.csv")
    sc = pd.read_csv(R / "genesis_friction/single_cell.csv")

    def draw(ax, task, tgt, setn, prot, title, readouts):
        for i, m in enumerate(MODELS):
            for ro, ls in readouts:
                d = la[(la.model == m) & (la.task == task) & (la.target == tgt) & (la.readout == ro) & (la.set == setn)]
                if prot:
                    d = d[d.protocol == prot]
                if task == "genesis_friction":
                    d = d[d.seed == "mean3"]
                d = d.sort_values("depth_pct")
                if d.empty:
                    continue
                ax.plot(d.depth_pct, d.value, ls=ls, color=COL[i], lw=2 if ls == "-" else 1.2,
                        label=f"{NICE_EN[m]} ({ro})" if ls == "-" else None, alpha=1 if ls == "-" else 0.7)
                if task == "genesis_friction":
                    r = sc[(sc.model == SC_NAME[m]) & (sc.target == ("mean speed" if tgt == "speed_mean" else "friction mu"))]
                    if len(r):
                        p = d[d.layer == int(r.iloc[0][f"{ro}_best_layer"])]
                        ax.plot(p.depth_pct, p.value, marker="*", ms=11, color=COL[i], mec="#fcfcfb", mew=1, ls="none")
                else:
                    b = best[(best.model == m) & (best.task == task) & (best.readout == ro)]
                    if len(b):
                        p = d[d.layer == int(b.iloc[0]["layer"])]
                        ax.plot(p.depth_pct, p.value, marker="*", ms=11, color=COL[i], mec="#fcfcfb", mew=1, ls="none")
        ax.set_title(title, fontsize=9, loc="left", color="#0b0b0b")
        ax.set_xlabel("relative depth (% of blocks; 0 = VGGT patch encoder)")
        ax.grid(True, color="#e6e5e0", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    ref = {"abo_mass": "ridge", "paco_material": "lda", "genesis_friction": "ridge"}
    for task, tgt, setn, prot, title in panels[:2]:
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        draw(ax, task, tgt, setn, prot, title + "\nsolid = MLP, dashed = " + ref[task] + "; ★ = layer chosen on validation",
             [("mlp", "-"), (ref[task], "--")])
        ax.legend(fontsize=7, frameon=False, ncol=2)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(R / f"fig_layerwise_{task}.{ext}", dpi=200)
        plt.close(fig)
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.5))
    for ax, (task, tgt, setn, prot, title) in zip(axs.ravel(), panels):
        draw(ax, task, tgt, setn, prot, title, [("mlp", "-"), (ref[task], "--")])
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, [x.replace(" (mlp)", "") for x in l], loc="lower center", ncol=6, frameon=False, fontsize=8)
    fig.suptitle("Layer-wise probes, 6 models (solid = MLP, dashed = ridge / LDA; ★ = validation-selected layer)", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    for ext in ("pdf", "png"):
        fig.savefig(R / f"fig_layerwise_all_tasks.{ext}", dpi=200)
    plt.close(fig)


def j(task, m):
    return json.loads((R / f"{task}/{m}/layerwise.json").read_text())


def last_key(js):
    return max(js["layers"], key=layer_of)


def spins(c):
    rr = json.loads((R / f"abo_spins_ridge/{c}/all/clipA/selected.json").read_text())
    pr = pd.read_csv(R / f"abo_spins_ridge/{c}/all/clipA/metrics_pooled.csv").set_index("protocol")["mae_log2"]
    md = {}
    for d in sorted((R / f"abo_spins/{c}/mlp").iterdir()):
        md[d.name] = json.loads((d / "metrics.json").read_text())
    best = min(md, key=lambda k: md[k]["val_mae_log2_in_domain"])
    full = json.loads((R / f"abo_spins/{c}/mlp_full/{best}/metrics.json").read_text())
    return {"ridge_layer": rr["selected_key"], "ridge_random": float(pr["in_domain_test"]), "ridge_loco": float(pr["loco"]),
            "mlp_layer": best.split("_")[1], "mlp_random": md[best]["in_domain_test"]["mae_log2"],
            "mlp_random_repeat": full["in_domain_test"]["mae_log2"], "mlp_loco": full["loco"]["mae_log2"],
            "candidates": ",".join(k.split("_")[1] for k in sorted(md, key=lambda k: layer_of(k.split("_")[1])))}


def table43():
    sc = pd.read_csv(R / "genesis_friction/single_cell.csv")
    rows = []
    for m in MODELS:
        jm, jp = j("abo_mass", m), j("paco_material", m)
        r = {"model": NICE[m], "model_id": m, "protocol": "single-image ABO mass136 / PACO single image / Genesis friction batch (layer-wise, layer selected on validation)"}
        rk, mk = jm["ridge_selected"], jm["mlp_selected"]
        r.update({"mass_ridge": jm["layers"][rk]["ridge"]["test_random"], "mass_ridge_layer": rk,
                  "mass_mlp": jm["layers"][mk]["mlp"]["test_random"], "mass_mlp_layer": mk,
                  "mass_ridge_loco": jm["layers"][rk]["ridge"]["test_loco"], "mass_mlp_loco": jm["layers"][mk]["mlp"].get("test_loco")})
        lk, pk = jp["lda_selected"], jp["mlp_selected"]
        r.update({"mat_lda_seen": jp["layers"][lk]["lda"]["test_seen_S1"], "mat_lda_layer": lk,
                  "mat_mlp_seen": jp["layers"][pk]["mlp"]["test_seen_S1"], "mat_mlp_layer": pk,
                  "mat_lda_unseen": jp["layers"][lk]["lda"]["test_unseen_S2uu"],
                  "mat_mlp_unseen": jp["layers"][pk]["mlp"]["test_unseen_S2uu"]})
        for tgt, tag in (("mean speed", "speed"), ("friction mu", "mu")):
            s = sc[(sc.model == SC_NAME[m]) & (sc.target == tgt)]
            s = s.iloc[0]
            r.update({f"{tag}_ridge": s["ridge_test"], f"{tag}_ridge_layer": f"L{int(s['ridge_best_layer'])}",
                      f"{tag}_mlp": s["mlp_test"], f"{tag}_mlp_layer": f"L{int(s['mlp_best_layer'])}"})
        L = last_key(jm)
        r.update({"lastblock_mass_ridge": jm["layers"][L]["ridge"]["test_random"], "lastblock_mass_mlp": jm["layers"][L]["mlp"]["test_random"]})
        Lp = last_key(jp)
        r.update({"lastblock_mat_lda_seen": jp["layers"][Lp]["lda"]["test_seen_S1"],
                  "lastblock_mat_mlp_seen": jp["layers"][Lp]["mlp"]["test_seen_S1"]})
        pm, pp = PREV_MASS[m], PREV_PACO[m]
        r.update({"prev_mass_ridge": pm[1], "prev_mass_mlp": pm[2], "prev_mass_key": pm[0], "prev_mat_lda_seen": pp[0],
                  "prev_mat_mlp_seen": pp[1]})
        d = DRAFT[m]
        r.update({"draft_mass_ridge": d[0], "draft_mass_mlp": d[1], "draft_mat_lda": d[2], "draft_mat_mlp": d[3],
                  "draft_speed_ridge": d[4], "draft_speed_mlp": d[5], "draft_mu_ridge": d[6], "draft_mu_mlp": d[7]})
        r["note"] = {"ltx25_22b": "PACO uses the LTX-specific pair subset (seen 8229 / unseen 6978 pairs; other rows 13893 / 11658), not ranked; sigma=0.420",
                     "cosmos25_2b": "sigma=0.255", "vggt_1b": "layer enc = DINOv2 patch-encoder output (index 0), Lk = k-th aggregator block pair",
                     "vjepa21_vitl": "draft mass 0.635 comes from the turntable-video protocol (see next row); draft material 0.696* source not found",
                     "qwen3vl_8b_vis": "draft mass 0.546 comes from the turntable-video protocol (see next row); draft material 0.677* source not found"}.get(m, "")
        rows.append(r)
        if m in ("vjepa21_vitl", "qwen3vl_8b_vis"):
            sp = spins(m)
            rows.append({"model": NICE[m] + " [turntable-video protocol]", "model_id": m,
                         "protocol": "ABO turntable videos (6934), random within-category split 5553/667/714, clipA (first 16 frames) target-mask pooling; "
                                     "5 candidate layers (" + sp["candidates"] + ") selected on validation; mass only",
                         "mass_ridge": sp["ridge_random"], "mass_ridge_layer": sp["ridge_layer"], "mass_ridge_loco": sp["ridge_loco"],
                         "mass_mlp": sp["mlp_random"], "mass_mlp_layer": sp["mlp_layer"], "mass_mlp_loco": sp["mlp_loco"],
                         "note": f"ridge rerun with release readout_spins.py on re-extracted features, bit-identical to the release; MLP newly trained in this run"
                                 f" (rerunning the selected layer over all folds gives {sp['mlp_random_repeat']:.3f} on the random split; the difference comes from dropout randomness); held-out-category evaluation over 41 categories",
                         "draft_mass_ridge": DRAFT[m][0]})
    t = pd.DataFrame(rows)
    return t


def table41():
    P = pd.read_csv(T / "results/video_encoders_single_image/table1_video_rows.csv").set_index("model")
    rows = []
    for m in ("vjepa21_vitg", "vjepa21_vitG", "videomaev2_g", "videoprism_l"):
        p = P.loc[m]
        rows.append({"model": p["name"], "model_id": m, "layer": p["paco_key"], "paco_pair_set_differs": bool(p["paco_pair_set_differs"]),
                     "seen_cos": p["paco_seen_cos"], "seen_logreg": p["paco_seen_logreg"], "seen_lda": p["paco_seen_lda"],
                     "seen_mlp": p["paco_seen_mlp"], "unseen_cos": p["paco_out_cos"], "unseen_logreg": p["paco_out_logreg"],
                     "unseen_lda": p["paco_out_lda"], "unseen_mlp": p["paco_out_mlp"], "n_pairs_seen": p["paco_n_seen"],
                     "n_pairs_unseen": p["paco_n_out"],
                     "note": "slightly smaller pair set (this model's own invalid instances additionally removed)" if bool(p["paco_pair_set_differs"]) else "",
                     "source": "paper_runs_20261105/results/video_encoders_single_image/table1_video_rows.csv (previous round, single image, layer selected on validation among 4 candidates)"})
    return pd.DataFrame(rows)


def table_layers(la):
    x = la[(la.seed.isin(["ens3", "-", "mean3"])) & (la.readout.isin(["mlp", "ridge", "lda"]))].copy()
    x["col"] = x["set"] + "_" + x["protocol"].astype(str).str.replace("3 splits (seeds 91801-3)", "3split", regex=False)
    w = x.pivot_table(index=["model", "task", "target", "key", "layer", "n_layers", "depth_pct", "readout"], columns="col",
                      values="value", aggfunc="first").reset_index()
    w = w.sort_values(["task", "target", "model", "readout", "layer"])
    return w


def fmt(v, nd=3):
    if isinstance(v, (float, np.floating)):
        return "" if np.isnan(v) else f"{v:.{nd}f}"
    return "" if v is None else str(v)


def to_md(df, path, title, nd=3):
    lines = [f"# {title}", "", "| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(r[c], nd).replace("|", "/") for c in df.columns) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def col_letter(i):
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def write_xlsx(path, sheets):
    """minimal OOXML writer (no openpyxl in any env): inline strings + numbers, one sheet per table."""
    def sheet_xml(df):
        out = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
               '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>']
        allrows = [list(df.columns)] + df.values.tolist()
        for ri, row in enumerate(allrows, 1):
            cells = []
            for ci, v in enumerate(row):
                ref = f"{col_letter(ci)}{ri}"
                if isinstance(v, (bool, np.bool_)):
                    v = str(bool(v))
                if isinstance(v, (int, float, np.integer, np.floating)) and not (isinstance(v, float) and np.isnan(v)):
                    cells.append(f'<c r="{ref}"><v>{float(v)!r}</v></c>')
                elif v is None or (isinstance(v, float) and np.isnan(v)):
                    continue
                else:
                    cells.append(f'<c r="{ref}" t="inlineStr"><is><t xml:space="preserve">{escape(str(v))}</t></is></c>')
            out.append(f'<row r="{ri}">' + "".join(cells) + "</row>")
        out.append("</sheetData></worksheet>")
        return "".join(out)

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        n = len(sheets)
        z.writestr("[Content_Types].xml",
                   '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                   '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                   '<Default Extension="xml" ContentType="application/xml"/>'
                   '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
                   + "".join(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                             for i in range(1, n + 1)) + "</Types>")
        z.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        z.writestr("xl/workbook.xml", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                   'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
                   + "".join(f'<sheet name="{escape(nm[:31])}" sheetId="{i}" r:id="rId{i}"/>' for i, (nm, _) in enumerate(sheets, 1))
                   + "</sheets></workbook>")
        z.writestr("xl/_rels/workbook.xml.rels", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   + "".join(f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>'
                             for i in range(1, n + 1)) + "</Relationships>")
        for i, (_, df) in enumerate(sheets, 1):
            z.writestr(f"xl/worksheets/sheet{i}.xml", sheet_xml(df))


def main():
    la = layerwise_all()
    figures(la)
    t43, t41, tl = table43(), table41(), table_layers(la)
    sc = pd.read_csv(R / "genesis_friction/scale/scale_table.csv")
    t43.to_csv(SUP / "T2_table4.3_completed.csv", index=False)
    t41.to_csv(SUP / "T1_table4.1_extra_rows_PACO.csv", index=False)
    tl.to_csv(SUP / "T3_per_layer.csv", index=False)
    sc.to_csv(SUP / "T4_scale_table_Genesis_mean_speed.csv", index=False)
    to_md(t43, SUP / "T2_table4.3_completed.md", "Table 4.3, completed (layer selected on validation; extra columns: last layer / previous round / draft)")
    to_md(t41, SUP / "T1_table4.1_extra_rows_PACO.md", "Table 4.1 extra rows: PACO material for 4 video models (previous round, single image)")
    to_md(tl, SUP / "T3_per_layer.md", "Per-layer data: 6 models x 4 tasks x every layer x MLP / ridge(LDA), validation and test", nd=4)
    to_md(sc, SUP / "T4_scale_table_Genesis_mean_speed.md", "Scale table: Genesis friction batch, mean speed", nd=4)
    write_xlsx(SUP / "supplementary_tables_20261106.xlsx", [("T1_table4.1_extra", t41), ("T2_table4.3_completed", t43), ("T3_per_layer", tl), ("T4_scale", sc)])
    print(t43[["model", "mass_ridge", "mass_ridge_layer", "mass_mlp", "mass_mlp_layer", "mat_lda_seen", "mat_lda_layer",
               "mat_mlp_seen", "mat_mlp_layer", "speed_ridge", "speed_mlp", "mu_ridge", "mu_mlp"]].to_string())


if __name__ == "__main__":
    main()
