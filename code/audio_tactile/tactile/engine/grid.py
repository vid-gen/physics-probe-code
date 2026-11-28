"""Config tables (csv) -> extraction tasks + evaluation tasks.

Table columns (one row = one feature matrix = one "config"):
  config        unique id (file-name safe, no '/'), e.g. sparsh-dino-base__inmain__patch_mean__L12
  enc           name written to the summary csvs (original naming, e.g. sparsh-dino-base,
                sparsh-dino-base-L3, sparsh-dino-base-inraw, tvl-vitb-inofficial)
  pool          patch_mean | register | cls | head | ...
  model         extractor key of engine/extract.py, or "external" (features supplied by others)
  input         input variant (inmain, inraw, video4, video4raw, inofficial, indiff,
                inofficialrot; free text for external rows)
  layer         block index (12 = last layer); free for external rows
  feature_file  blank for engine-extracted rows (derived); absolute .npy path for external rows
                (float32 [29104, d], rows = WORK/outputs/R1/features/index.parquet order)
  ready_marker  optional absolute path that must exist before the row is evaluated
  env           conda env for extraction (touch_probe / touch_tvl / ...); evaluation always
                runs in touch_probe
  methods       ';'-separated subset of P0;P1supcon;P1pair
  split_seeds   ';'-separated subset of 0;1;2
  group         free tag (main / register / tvl / layers / inraw / external ...)
  note          free text
Optional column (absent = blank; tables without it behave exactly as before):
  feat_transform  "" (identity) | "pca768_train" (per-fold PCA->768 fitted on the fold's training
                  materials, engine/feat_transform.py; pixel baseline)
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

WORK = Path(__file__).resolve().parents[1]
FEAT_DIR = WORK / "outputs" / "features"
COLS = ["config", "enc", "pool", "model", "input", "layer", "feature_file", "ready_marker",
        "env", "methods", "split_seeds", "group", "note"]
OPTIONAL = ["feat_transform"]


def load_table(path: Path | str) -> pd.DataFrame:
    t = pd.read_csv(path, dtype=str, keep_default_na=False, comment="#")
    missing = [c for c in COLS if c not in t.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    t = t[COLS + [c for c in OPTIONAL if c in t.columns]].copy()
    for c in OPTIONAL:
        if c not in t.columns:
            t[c] = ""
    t["layer"] = t["layer"].replace("", "12")
    t["env"] = t["env"].replace("", "touch_probe")
    t["methods"] = t["methods"].replace("", "P0;P1supcon;P1pair")
    t["split_seeds"] = t["split_seeds"].replace("", "0;1;2")
    der = t.feature_file == ""
    if (der & (t.model == "external")).any():
        raise ValueError(f"{path}: external rows need feature_file")
    t.loc[der, "feature_file"] = [
        str(FEAT_DIR / f"{m}_{i}_{p}_L{int(l)}.npy")
        for m, i, p, l in zip(t.model[der], t.input[der], t.pool[der], t.layer[der])]
    if t.config.duplicated().any():
        raise ValueError(f"{path}: duplicate config ids {t.config[t.config.duplicated()].tolist()}")
    if t.config.str.contains("/").any():
        raise ValueError("config ids must not contain '/'")
    return t


def load_tables(paths) -> pd.DataFrame:
    ts = [load_table(p) for p in paths]
    t = pd.concat(ts, ignore_index=True) if ts else pd.DataFrame(columns=COLS)
    if t.config.duplicated().any():
        raise ValueError(f"duplicate config ids across tables: "
                         f"{t.config[t.config.duplicated()].tolist()}")
    return t


def meta_path(model: str, inp: str) -> Path:
    return FEAT_DIR / f"{model}_{inp}_meta.json"


def extract_tasks(t: pd.DataFrame) -> list[dict]:
    out = []
    for (m, i), g in t[t.model != "external"].groupby(["model", "input"], sort=True):
        out.append({"name": f"ext__{m}__{i}", "kind": "extract", "model": m, "input": i,
                    "env": g.env.iloc[0], "done": meta_path(m, i)})
    return out


def eval_tasks(t: pd.DataFrame, out_root: Path) -> list[dict]:
    out = []
    for r in t.itertuples(index=False):
        for s in [int(x) for x in r.split_seeds.split(";") if x != ""]:
            for meth in [x for x in r.methods.split(";") if x != ""]:
                deps = [Path(r.feature_file)]
                if r.model != "external":
                    deps.append(meta_path(r.model, r.input))
                if r.ready_marker:
                    deps.append(Path(r.ready_marker))
                out.append({"name": f"ev__{r.config}__s{s}__{meth}", "kind": "eval",
                            "config": r.config, "seed": s, "method": meth, "deps": deps,
                            "done": out_root / "runs" / r.config / f"seed{s}" / meth / "DONE.json",
                            "model": r.model, "input": r.input})
    return out
