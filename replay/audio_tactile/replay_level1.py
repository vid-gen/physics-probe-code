"""Level-1 replay for the audio (RealImpact) and tactile (RCT) tables.

Recomputes every paper number of Tables 4, 11, 12, 13, 17 (and the matching sentences of the
Object Properties paragraph) from the released per-sample prediction files, using the released
metric code:
  audio material pairs   code/audio_tactile/audio/src/ri_material_probe.py::auroc_torch
  audio classification   code/audio_tactile/audio/src/ri_material_multiclass.py::confusion / macro_f1
  tactile pairs          code/audio_tactile/tactile/src/touch_probe/metrics.py::pair_metrics

Run from anywhere (CPU only, < 2 min):
  python replay/audio_tactile/replay_level1.py            # release root is found from this file
Writes replay/audio_tactile/replay_cells.csv and replay/audio_tactile/replay_errors.csv.
"""
import os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(R, "code/audio_tactile/audio/src"))
sys.path.insert(0, os.path.join(R, "code/audio_tactile/tactile/src"))
import torch
from ri_material_probe import auroc_torch
from ri_material_multiclass import confusion, macro_f1
from touch_probe.metrics import pair_metrics

P = os.path.join(R, "predictions/audio_tactile")
SEL = os.path.join(R, "readouts/audio_tactile/audio")
CFG = pd.read_csv(os.path.join(SEL, "selected_configs_paper.csv"))
def src_runs(exp, enc):
    """Per-run full-precision test metrics of the selected configuration (released selection logs)."""
    c = CFG[(CFG.experiment == exp) & (CFG.encoder == enc)].iloc[0]
    r = pd.read_csv(os.path.join(SEL, "selection_logs", c.source_results.replace("outputs/", "", 1)))
    pool = {"mean_2s": "mean", "onset_0.5s": "onset", "none": "na"}[c.pool]
    q = (r.encoder == enc) & (r.version == "raw") & (r.pool == pool) & (r.layer == int(c.layer_stored))
    if "subset" in r.columns: q &= (r.subset == "mic7")
    q &= (r.probe == "linear") if "probe" in r.columns else True
    return r[q], c
cells = []
def add(item, cell, paper, replay, n, note=""):
    cells.append(dict(item=item, cell=cell, paper_value=paper, replay_value=replay, n_samples=n, note=note))

T17 = [("BEATs", "beats_raw_mic7_mean_L8", 0.487, 0.041), ("AudioMAE", "audiomae_raw_mic7_onset_L4", 0.394, 0.026),
       ("AST", "ast_raw_mic7_onset_L4", 0.438, 0.039), ("Whisper-large-v3", "whisper_raw_mic7_mean_L24", 0.540, 0.049),
       ("Qwen2.5-Omni (audio)", "qwenomni_raw_mic7_mean_L32", 0.535, 0.080), ("Random BEATs", "beats_rand_raw_mic7_mean_L8", 0.316, 0.038),
       ("Log-mel statistics", "logmel_raw_mic7_na_L0", 0.418, 0.051), ("RMS level", "rms_raw_mic7_na_L0", 0.349, 0.038)]
for name, tag, pm, ps in T17:
    d = pd.read_csv(f"{P}/audio/distance_central_mic_linear/{tag}_linear.csv")
    accs = d.assign(c=d.y_true_bin == d.y_pred_bin).groupby(["seed", "fold"]).c.mean()
    assert len(accs) == 15
    add("Table 17", f"{name} | accuracy mean", pm, accs.mean(), len(d))
    add("Table 17", f"{name} | accuracy SD", ps, accs.std(ddof=1), len(d))
    rr, _ = src_runs("distance", tag.split("_raw")[0]); assert len(rr) == 15
    add("Table 17 (per-run results)", f"{name} | accuracy mean", pm, rr.acc.mean(), 15, "full-precision per-run test accuracy from the released selection log")
    add("Table 17 (per-run results)", f"{name} | accuracy SD", ps, rr.acc.std(ddof=1), 15, "full-precision per-run test accuracy from the released selection log")

T13 = [("BEATs", "beats_raw_looobj_onset_L4_linear", 0.716, 0.615), ("AudioMAE", "audiomae_raw_looobj_onset_L12_linear", 0.687, 0.573),
       ("AST", "ast_raw_looobj_mean_L12_linear", 0.676, 0.595), ("Whisper-large-v3", "whisper_raw_looobj_mean_L32_linear", 0.765, 0.622),
       ("Qwen2.5-Omni (audio)", "qwenomni_raw_looobj_onset_L8_linear", 0.759, 0.615), ("Random BEATs", "beats_rand_raw_looobj_onset_L8_linear", 0.625, 0.553),
       ("Log-mel statistics", "logmel_raw_looobj_na_L0_linear", 0.600, 0.458), ("Majority class", "majority_na_looobj_na_L0_majority", 0.500, 0.167)]
MATS = ["Ceramic", "Metal", "Plastic", "Glass"]
for name, tag, pa, pf in T13:
    d = pd.read_csv(f"{P}/audio/material_multiclass_object_heldout_linear/{tag}.csv")
    y = d.y_true.map(MATS.index).values; p = d.y_pred.map(MATS.index).values
    cm = confusion(y, p)
    add("Table 13", f"{name} | accuracy (pooled out-of-fold)", pa, float((y == p).mean()), len(d))
    add("Table 13", f"{name} | macro-F1 (pooled out-of-fold)", pf, float(macro_f1(cm)), len(d))
    enc = tag.split("_raw")[0].split("_na")[0]
    if enc != "majority":
        c = CFG[(CFG.experiment == "material_multiclass") & (CFG.encoder == enc)].iloc[0]
        sm = pd.read_csv(os.path.join(SEL, "selection_logs", c.source_results.replace("outputs/", "", 1).replace("results.csv", "summary.csv")))
        pool = {"mean_2s": "mean", "onset_0.5s": "onset", "none": "na"}[c.pool]
        sm = sm[(sm.encoder == enc) & (sm.version == "raw") & (sm.pool == pool) & (sm.layer == int(c.layer_stored)) & (sm.probe == "linear")]
        assert len(sm) == 1
        add("Table 13 (run summary)", f"{name} | accuracy (pooled out-of-fold)", pa, float(sm.seg_acc.iloc[0]), 16800, "full-precision pooled value from the released run summary")
        add("Table 13 (run summary)", f"{name} | macro-F1 (pooled out-of-fold)", pf, float(sm.macro_f1.iloc[0]), 16800, "full-precision pooled value from the released run summary")

T12 = [("Random BEATs", "beats_rand_raw_lomo_mean_L4_H1", 0.704, 0.104), ("BEATs", "beats_raw_lomo_mean_L12_H1", 0.734, 0.093),
       ("AudioMAE", "audiomae_raw_lomo_onset_L8_H1", 0.736, 0.125), ("AST", "ast_raw_lomo_mean_L4_H1", 0.709, 0.156),
       ("Whisper-large-v3", "whisper_raw_lomo_onset_L24_H1", 0.735, 0.129), ("Qwen2.5-Omni (audio)", "qwenomni_raw_lomo_mean_L16_H1", 0.730, 0.110)]
au_means = {}
for name, tag, pm, ps in T12:
    z = np.load(f"{P}/audio/material_heldout_linear_projection/{tag}.npz")
    y = torch.from_numpy(z["same"].astype(np.int64)); fold = z["fold"]
    vals = []
    for k in range(z["scores"].shape[0]):
        s = torch.from_numpy(z["scores"][k].astype(np.float64))
        for f in range(4):
            m = fold == f
            vals.append(auroc_torch(s[m], y[m]))
    vals = np.array(vals); stored = z["auroc"].ravel()
    add("Table 12", f"{name} | mean AUROC", pm, vals.mean(), len(y),
        f"from float16 scores; stored full-precision mean {stored.mean():.6f}; max per-run |float16 - stored| {np.abs(vals - stored).max():.2e}")
    add("Table 12", f"{name} | SD", ps, vals.std(ddof=1), len(y), f"stored full-precision SD {stored.std(ddof=1):.6f}")
    au_means[name] = round(vals.mean(), 3)
base = au_means["Random BEATs"]; dmax = max(v - base for k, v in au_means.items() if k != "Random BEATs")
PAPER_GAIN = {"BEATs": (0.030, 0.938), "AudioMAE": (0.032, 1.000), "AST": (0.005, 0.156), "Whisper-large-v3": (0.031, 0.969), "Qwen2.5-Omni (audio)": (0.026, 0.813)}
for k, (g, b) in PAPER_GAIN.items():
    add("Table 12", f"{k} | gain over Random BEATs (from rounded values)", g, au_means[k] - base, 0)
    add("Table 12", f"{k} | bar length (gain / max gain)", b, (au_means[k] - base) / dmax, 0)

TAC = [("SPARSH-DINO ViT-B", "sparsh-dino-base__inmain__patch_mean__L12", 0.685, 0.939, None),
       ("SPARSH-DINO ViT-S", "sparsh-dino-small__inmain__patch_mean__L12", 0.693, 0.932, None),
       ("SPARSH-DINOv2 ViT-B", "sparsh-dinov2-base__inmain__patch_mean__L12", 0.694, 0.943, 3),
       ("SPARSH-MAE ViT-B", "sparsh-mae-base__inmain__patch_mean__L12", 0.717, 0.949, 1),
       ("SPARSH-IJEPA ViT-B", "sparsh-ijepa-base__inmain__patch_mean__L12", 0.632, 0.919, 9),
       ("SPARSH-VJEPA ViT-B", "sparsh-vjepa-base__video4__patch_mean__L12", 0.725, 0.938, 5),
       ("TVL ViT-B", "tvl-vitb__inofficial__patch_mean__L12", 0.564, 0.903, 11),
       ("UniTouch ViT-L/14", "unitouch__official__patch_mean__Llast", 0.560, 0.904, 10),
       ("AnyTouch ViT-L/14", "anytouch__official__patch_mean__Llast", 0.655, 0.930, 7),
       ("T3-Large", "t3-large__official__patch_mean__Llast", 0.566, 0.902, 12),
       ("Image DINOv2 ViT-B/14", "dinov2-vitb14__bgsub__patch_mean__L12", 0.692, 0.925, 8),
       ("Image MAE ViT-B/16", "mae-vitb16__bgsub__patch_mean__L12", 0.649, 0.936, 6),
       ("Image I-JEPA ViT-H/14", "ijepa-vith14__bgsub__patch_mean__L32", 0.699, 0.947, 2),
       ("V-JEPA 1 ViT-L/16", "vjepa1-vitl16__bgsub__patch_mean__L24", 0.683, 0.943, 3)]
T11_RANK = {"SPARSH-DINO ViT-B": 6, "SPARSH-DINO ViT-S": 7, "SPARSH-DINOv2 ViT-B": 4, "SPARSH-MAE ViT-B": 1, "SPARSH-IJEPA ViT-B": 11,
            "SPARSH-VJEPA ViT-B": 3, "TVL ViT-B": 12, "UniTouch ViT-L/14": 12, "AnyTouch ViT-L/14": 10, "T3-Large": 12,
            "Image DINOv2 ViT-B/14": 8, "Image MAE ViT-B/16": 9, "Image I-JEPA ViT-H/14": 2, "V-JEPA 1 ViT-L/16": 5}
def tac_auroc(cfg, method):
    d = pd.read_parquet(f"{P}/tactile/{cfg}/partition0/{method}/pred_seq.parquet")
    return pair_metrics(d.sim.to_numpy(np.float64), d.label.to_numpy())["auroc"], len(d)
res = {}
for name, cfg, pc, pp, _ in TAC + [("Pixel baseline", "pixel32gray__inmain__raw__Llast", 0.697, 0.884, None)]:
    c, n = tac_auroc(cfg, "cosine"); p, _ = tac_auroc(cfg, "contrastive_projection")
    res[name] = (c, p)
    add("Table 11", f"{name} | cosine AUROC", pc, c, n)
    add("Table 11", f"{name} | projection AUROC", pp, p, n)
    if name != "SPARSH-DINO ViT-S" and name != "SPARSH-DINO ViT-B":
        add("Table 4", f"{name} | projection AUROC", pp, p, n)
pb_c, pb_p = [round(v, 3) for v in res["Pixel baseline"]]
names = [t[0] for t in TAC]
rc = {k: round(res[k][0], 3) for k in names}; rp = {k: round(res[k][1], 3) for k in names}
def comp_rank(vals):
    return {k: 1 + sum(v2 > v for v2 in vals.values()) for k, v in vals.items()}
def avg_rank(vals):
    return {k: 1 + sum(v2 > v for v2 in vals.values()) + (sum(v2 == v for v2 in vals.values()) - 1) / 2 for k, v in vals.items()}
r_c, r_p = avg_rank(rc), avg_rank(rp)
avg = {k: (r_c[k] + r_p[k]) / 2 for k in names}
r_avg = {k: 1 + sum(v2 < v for v2 in avg.values()) for k, v in avg.items()}
mc = max(abs(v - pb_c) for v in rc.values()); mp = max(abs(v - pb_p) for v in rp.values())
for name in names:
    add("Table 11", f"{name} | rank (mean of per-column ranks)", T11_RANK[name], r_avg[name], 0)
    add("Table 11", f"{name} | cosine bar length", None, abs(rc[name] - pb_c) / mc, 0, "bar = |value - pixel baseline| / column max")
    add("Table 11", f"{name} | projection bar length", None, abs(rp[name] - pb_p) / mp, 0, "bar = |value - pixel baseline| / column max")
t4 = [t for t in TAC if t[4] is not None]
rp4 = {t[0]: rp[t[0]] for t in t4}; r4 = comp_rank(rp4); mp4 = max(v - pb_p for v in rp4.values())
for name, cfg, pc, pp, rk in t4:
    add("Table 4", f"{name} | rank (projection AUROC)", rk, r4[name], 0)
    add("Table 4", f"{name} | bar length", None, (rp4[name] - pb_p) / mp4, 0, "bar = (value - pixel baseline) / max gain")
add("Section 4 Object Properties", "SPARSH-MAE projection AUROC 0.949", 0.949, res["SPARSH-MAE ViT-B"][1], 0)
add("Section 4 Object Properties", "I-JEPA projection AUROC 0.947", 0.947, res["Image I-JEPA ViT-H/14"][1], 0)
add("Section 4 Object Properties", "V-JEPA 1 projection AUROC 0.943", 0.943, res["V-JEPA 1 ViT-L/16"][1], 0)
add("Section 4 Object Properties", "pixel baseline projection AUROC 0.884", 0.884, res["Pixel baseline"][1], 0)
add("Section 4 Object Properties", "best audio mean AUROC 0.736", 0.736, au_means["AudioMAE"], 0)
add("Section 4 Object Properties", "random-weight BEATs mean AUROC 0.704", 0.704, au_means["Random BEATs"], 0)

df = pd.DataFrame(cells)
def status(r):
    if r.paper_value is None or pd.isna(r.paper_value): return "derived"
    e = abs(float(r.replay_value) - float(r.paper_value))
    if e < 1e-9: return "exact"
    if e <= 0.0005 + 1e-9: return "rounding"
    if r.item in ("Table 17", "Table 13") and e <= 0.0015:
        return "float16_argmax"
    return "mismatch"
df["abs_err"] = [None if pd.isna(r.paper_value) else abs(float(r.replay_value) - float(r.paper_value)) for r in df.itertuples()]
df["status"] = [status(r) for r in df.itertuples()]
df.to_csv(os.path.join(HERE, "replay_cells.csv"), index=False, float_format="%.6f")
err = []
for item, g in df.groupby("item", sort=False):
    g2 = g[g.status != "derived"]
    err.append(dict(item=item, level=1, n_samples=int(g.n_samples.max()), max_abs_err=g2.abs_err.max(),
                    metric_paper="; ".join(f"{c}={v}" for c, v in zip(g2.cell[:3], g2.paper_value[:3])) + " ...",
                    metric_replay="; ".join(f"{c}={v:.4f}" for c, v in zip(g2.cell[:3], g2.replay_value[:3])) + " ...",
                    status=("mismatch" if (g2.status == "mismatch").any() else
                            "ok_float16_argmax" if (g2.status == "float16_argmax").any() else "ok"),
                    note=f"{len(g2)} paper cells checked ({(g2.status=='exact').sum()} exact, {(g2.status=='rounding').sum()} within 3-decimal rounding, "
                         f"{(g2.status=='float16_argmax').sum()} off by <=0.0015 from float16 argmax ties, {(g2.status=='mismatch').sum()} mismatch); {len(g)-len(g2)} derived cells (bars) recomputed"))
out = pd.DataFrame(err)
p = os.path.join(HERE, "replay_errors.csv")
if os.path.exists(p):
    old = pd.read_csv(p); out = pd.concat([out, old[old.level == 3]])
out.to_csv(p, index=False)
print(df.status.value_counts().to_string()); print(df[df.status == "mismatch"].to_string())
