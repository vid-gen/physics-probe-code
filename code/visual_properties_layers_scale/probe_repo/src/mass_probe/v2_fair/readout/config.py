"""Constants and paths of the protocol v2 (fair rerun) readout layer. Shared by all models, defined in one place.

Hyperparameters identical to v1 are always imported from the v1 modules (read-only); their values are not copied here.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Tuple

from mass_probe.material_pair.readout import C_GRID as V1_C_GRID
from mass_probe.material_pair.readout import R3_PCA_DIM as V1_R3_PCA_DIM
from mass_probe.probes.ridge import DEFAULT_RIDGE_ALPHAS as V1_RIDGE_ALPHAS

REPO: Path = Path(__file__).resolve().parents[4]
ROOT: Path = Path(os.environ.get("MASS_PROBE_ROOT", os.environ.get("DATA_ROOT", "")))
DIFF_ENC: Path = ROOT / "diffusion_encoder"

PROTOCOL_VERSION = "v2_fair"

MASS_MANIFEST = "data/manifests/abo_mass136.parquet"
MASS_LABEL = "target_log2_mass"
MASS_GROUP = "group_key"
MASS_REP = "target_mask"
MASS_ALPHAS: Tuple[float, ...] = tuple(V1_RIDGE_ALPHAS)
LOCO_MIN_CLASS = 15
LOCO_TRAIN_BUCKET_MAX = 90
ALPHA_TIE_PREFER = "larger"
ALPHA_TIE_REL_TOL = 1e-12
ALPHA_NEAR_TIE_DIAG = 1e-6

MATERIAL_DATASETS = ("abo", "paco")
MATERIAL_PAIRS = {ds: f"data/manifests/material_pair_{ds}_pairs.parquet" for ds in MATERIAL_DATASETS}
MATERIAL_CANON_INDEX = {ds: f"features/material_pair/{ds}/vitl16/index.parquet" for ds in MATERIAL_DATASETS}
S2_FOLDS_ALL = (0, 1, 2, 3)
S2_UU_FOLDS: Dict[str, Tuple[int, ...]] = {"abo": (0, 1, 2, 3), "paco": (0, 1, 2)}
SPLITS = ("S1",) + tuple(f"S2_f{k}" for k in S2_FOLDS_ALL) + ("S3",)
C_GRID: Tuple[float, ...] = tuple(V1_C_GRID)
MATERIAL_MIN_HARD = 1
MATERIAL_MIN_HARD_SENS = 4
UNION_MIN_SIDE = 500
MATERIAL_UNRANKED_DEFAULT = frozenset({"siglip2_so400m_naflex"})
UNION_EXCLUDE_DEFAULT = frozenset({"siglip2_so400m_naflex"})
MASS_UNRANKED_DEFAULT: frozenset = frozenset()
PARAMS_OVERRIDE = {"dit_xl2": (675.1, "v1 table: 749.8 (incl. VAE etc.); v2 counts only the denoising network, same convention as sit")}
R3_PCA_DIM: int = int(V1_R3_PCA_DIM)
MATERIAL_FEATURE_PREFIX = "meanpool_norm_"

BOOT_REPS = 2000
BOOT_SEED = 0
CI_LEVEL = 0.95

FEATURES_V2 = REPO / "features/v2_fair"
RESULTS_V2 = REPO / "results/v2_fair"
TABLES_V2 = DIFF_ENC / "summary_tables/v2"
INVALID_UNION_PATH = REPO / "data/manifests/material_invalid_union_v2.json"
V1_LEADERBOARDS = {
    "mass": REPO / "results/flow_probe/summary/leaderboard_mass_with_flow.csv",
    "abo": REPO / "results/flow_probe/summary/leaderboard_material_abo_with_flow.csv",
    "paco": REPO / "results/flow_probe/summary/leaderboard_material_paco_with_flow.csv",
}
V2_TASK_DIRS = {"mass": "mass136", "abo": "abo_material", "paco": "paco_material"}
