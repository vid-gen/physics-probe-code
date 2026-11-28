"""Material-disjoint 5-fold splits.

Outer: StratifiedGroupKFold(5, shuffle=True, random_state=seed) over the usable_pair
*sequences* (sample unit), y = category7, groups = material_id, so every material is in
exactly one test fold. Inner: per fold, the training materials are split material-level,
stratified by category7, with train_test_split(test_size=0.15, random_state=seed) -> val.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

N_SPLITS = 5
VAL_FRAC = 0.15


def usable_sequences(manifest: pd.DataFrame) -> pd.DataFrame:
    seqs = (manifest[manifest.usable_pair]
            .drop_duplicates("sequence_id")[["sequence_id", "material_id", "category7", "sensor"]]
            .sort_values("sequence_id").reset_index(drop=True))
    return seqs


def make_material_splits(manifest: pd.DataFrame, seed: int, n_splits: int = N_SPLITS,
                         val_frac: float = VAL_FRAC) -> pd.DataFrame:
    """Return one row per (material, fold): material_id, fold, role in {train, val, test}."""
    seqs = usable_sequences(manifest)
    mat_cat = seqs.drop_duplicates("material_id").set_index("material_id").category7.sort_index()
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rows = []
    for fold, (_, te) in enumerate(sgkf.split(seqs, seqs.category7, groups=seqs.material_id)):
        test_mats = sorted(seqs.material_id.iloc[te].unique())
        train_pool = sorted(set(mat_cat.index) - set(test_mats))
        tr_mats, val_mats = train_test_split(
            train_pool, test_size=val_frac, stratify=mat_cat.loc[train_pool].to_numpy(),
            random_state=seed)
        for m in tr_mats:
            rows.append((m, fold, "train"))
        for m in val_mats:
            rows.append((m, fold, "val"))
        for m in test_mats:
            rows.append((m, fold, "test"))
    out = pd.DataFrame(rows, columns=["material_id", "fold", "role"])
    return out.sort_values(["fold", "role", "material_id"]).reset_index(drop=True)
