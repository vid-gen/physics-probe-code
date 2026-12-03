"""Unified key selection: the same function for all models, using only the in-domain val split; test / LOCO are
reported only and do not take part in selection.

Mass: argmin of in-domain val MAE_log2 (ridge train -> val, alpha selected on val).
Material: argmax of the mean R3 val bacc over the S2 folds (f0-f3, including the PACO f3 val pairs).
Tie-breaking rules (fixed in advance, consistent with and completing v1 scripts/62):
  mass: val MAE ascending -> lower noise first -> candidate order (order in the store);
  material: mean val bacc descending -> S1 R3 val bacc descending -> lower noise first -> candidate order.
Output selected.json: the selected key + val metrics of all candidates (plus report-only test metrics, for heatmaps),
stating explicitly that test was not used.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .config import PROTOCOL_VERSION
from .stores import parse_key

MASS_CRITERION = ("argmin in-domain val MAE_log2 (ridge: StandardScaler(train) + exact ridge, alpha selected on val); "
                  "ties -> lower noise -> candidate order; test/LOCO not used")
MATERIAL_CRITERION = ("argmax mean R3 val bacc over S2 folds (f0-f3); ties -> higher S1 R3 val bacc -> lower noise -> "
                      "candidate order; test not used")

REPORT_ONLY_PREFIXES = ("test_", "loco_", "in_domain_test_", "report_")


def _with_order(cands: pd.DataFrame) -> pd.DataFrame:
    c = cands.copy().reset_index(drop=True)
    c["cand_order"] = np.arange(len(c))
    parsed = [parse_key(str(k)) for k in c["key"]]
    c["position"] = [p[0] for p in parsed]
    c["noise"] = [p[1] for p in parsed]
    c["noise_unit"] = [p[2] for p in parsed]
    return c


def rank_mass(cands: pd.DataFrame) -> pd.DataFrame:
    """``cands`` has at least key, val_mae_log2. Returns the table sorted by the selection rule with val_rank (row 1 = selected)."""
    c = _with_order(cands)
    if not np.isfinite(c["val_mae_log2"]).any():
        raise ValueError("val MAE is non-finite for all candidates")
    c = c.sort_values(["val_mae_log2", "noise", "cand_order"], ascending=[True, True, True], kind="stable",
                      na_position="last")
    c.insert(0, "val_rank", np.arange(1, len(c) + 1))
    return c.reset_index(drop=True)


def rank_material(cands: pd.DataFrame) -> pd.DataFrame:
    """``cands`` has at least key, val_bacc_R3_S2_mean, val_bacc_R3_S1."""
    c = _with_order(cands)
    if not np.isfinite(c["val_bacc_R3_S2_mean"]).any():
        raise ValueError("val bacc is non-finite for all candidates")
    c = c.sort_values(["val_bacc_R3_S2_mean", "val_bacc_R3_S1", "noise", "cand_order"],
                      ascending=[False, False, True, True], kind="stable", na_position="last")
    c.insert(0, "val_rank", np.arange(1, len(c) + 1))
    return c.reset_index(drop=True)


def write_selected(ranked: pd.DataFrame, out_dir: Path, *, task: str, model: str, extra: Optional[Dict[str, Any]] = None,
                   ) -> Dict[str, Any]:
    """Write selected.json (with val metrics of all candidates) and candidates.csv. Returns the selected dict."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(out_dir / "candidates.csv", index=False)
    best = ranked.iloc[0]
    val_col = "val_mae_log2" if task == "mass" else "val_bacc_R3_S2_mean"
    cand_records: List[Dict[str, Any]] = []
    for _, r in ranked.iterrows():
        rec = {k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()}
        cand_records.append(rec)
    sel = {
        "protocol_version": PROTOCOL_VERSION,
        "task": task, "model": model,
        "selected_key": str(best["key"]), "position": str(best["position"]), "noise": float(best["noise"]),
        "noise_unit": str(best["noise_unit"]),
        "criterion": MASS_CRITERION if task == "mass" else MATERIAL_CRITERION,
        "selection_metric": val_col, "selected_val": float(best[val_col]),
        "n_candidates": int(len(ranked)),
        "report_only_columns": [c for c in ranked.columns if c.startswith(REPORT_ONLY_PREFIXES)],
        "candidates": cand_records,
    }
    if extra:
        sel.update(extra)
    (out_dir / "selected.json").write_text(json.dumps(sel, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    return sel
