"""Evaluation pairs inside the test materials of one fold.

positives: every unordered pair of items from the same material but different sequences
           (full enumeration).
negatives: items from different materials; n_neg = neg_ratio * n_pos, sampled without
           replacement separately in the same_sensor=True / False strata so that
           n_neg(stratum) = neg_ratio * n_pos(stratum) -> identical same_sensor proportion.
Each pair is stored once with a_id < b_id (lexicographic).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PAIR_COLUMNS = ["a_id", "b_id", "label", "same_sensor", "same_category7", "fold"]
NEG_RATIO = 5


def _pair_frame(items: pd.DataFrame, i: np.ndarray, j: np.ndarray, label: int,
                fold: int) -> pd.DataFrame:
    a = items.id.to_numpy()[i]
    b = items.id.to_numpy()[j]
    swap = a > b
    a2 = np.where(swap, b, a)
    b2 = np.where(swap, a, b)
    return pd.DataFrame({
        "a_id": a2,
        "b_id": b2,
        "label": np.full(len(i), label, dtype=np.int8),
        "same_sensor": items.sensor.to_numpy()[i] == items.sensor.to_numpy()[j],
        "same_category7": items.category7.to_numpy()[i] == items.category7.to_numpy()[j],
        "fold": np.full(len(i), fold, dtype=np.int64),
    })


def build_pairs(items: pd.DataFrame, fold: int, rng: np.random.Generator,
                neg_ratio: int = NEG_RATIO) -> pd.DataFrame:
    """items: columns id, sequence_id, material_id, sensor, category7 (one row per sample)."""
    items = items.sort_values("id").reset_index(drop=True)
    if items.id.duplicated().any():
        raise ValueError("duplicate item ids")
    n = len(items)
    iu, ju = np.triu_indices(n, k=1)
    mat = items.material_id.to_numpy()
    seq = items.sequence_id.to_numpy()
    sen = items.sensor.to_numpy()
    same_mat = mat[iu] == mat[ju]
    pos = same_mat & (seq[iu] != seq[ju])
    neg = ~same_mat
    pi, pj = iu[pos], ju[pos]
    parts = [_pair_frame(items, pi, pj, 1, fold)]
    pos_same_sensor = sen[pi] == sen[pj]
    ni_all, nj_all = iu[neg], ju[neg]
    neg_same_sensor = sen[ni_all] == sen[nj_all]
    for stratum in (True, False):
        need = neg_ratio * int((pos_same_sensor == stratum).sum())
        cand = np.flatnonzero(neg_same_sensor == stratum)
        if need > len(cand):
            raise ValueError(f"fold {fold}: need {need} negatives with same_sensor={stratum}, "
                             f"only {len(cand)} candidates")
        pick = np.sort(rng.choice(cand, size=need, replace=False))
        parts.append(_pair_frame(items, ni_all[pick], nj_all[pick], 0, fold))
    out = pd.concat(parts, ignore_index=True)
    return out[PAIR_COLUMNS].sort_values(["label", "a_id", "b_id"], ascending=[False, True, True],
                                         kind="mergesort").reset_index(drop=True)


def frame_items(manifest: pd.DataFrame, materials: list[str]) -> pd.DataFrame:
    """usable_pair & uniform5 frames of the given materials; id = frame_id."""
    m = manifest[manifest.usable_pair & manifest.uniform5 & manifest.material_id.isin(materials)]
    return m.rename(columns={"frame_id": "id"})[
        ["id", "sequence_id", "material_id", "sensor", "category7"]].copy()


def seq_items(manifest: pd.DataFrame, materials: list[str]) -> pd.DataFrame:
    """usable_pair sequences of the given materials; id = sequence_id."""
    m = manifest[manifest.usable_pair & manifest.material_id.isin(materials)].drop_duplicates(
        "sequence_id")
    out = m[["sequence_id", "material_id", "sensor", "category7"]].copy()
    out.insert(0, "id", out.sequence_id)
    return out
