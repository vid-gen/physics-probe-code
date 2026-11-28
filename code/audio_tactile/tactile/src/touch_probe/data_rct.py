"""RCT dataset manifest construction.

One row per tactile frame file under
``materials/material_<id>/tactile_data/position_<p>/sensor_<s>/contact_frames/depth_<z>.png``.

Rules:
  D1  material 070020 -> category7 = Plastic_Rubber (catalog lookup fails for it).
  D2  byte-identical cross-sensor copies -> is_duplicate=True (keep the original, see
      ``mark_duplicates``); excluded from pairs / training.
  D3  short sequences -> exclude_reason "short_seq".
  D4  two files at the same z (first contact) -> keep depth_<int>.0.png, the other
      (depth_<int>.png) gets exclude_reason "dup_first_frame".
  D5  frames that are not 640x480 -> exclude_reason "resolution_mismatch".
  D6  frames without a force row -> exclude_reason "no_force" (only excluded from the force
      positive control; still usable for pairs).
  D7  material_id = folder name.
  frame_idx: z descending, 0 = first contact (largest z); dup_first_frame rows get NA.
  uniform5: per sequence, frame_idx in round_half_up(np.linspace(0, n-1, 5)).
"""

from __future__ import annotations
import os

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path((os.environ.get("OUTPUT_ROOT", ".") + "/tactile/work"))
DATA_ROOT = ROOT / "data" / "rct" / "extracted" / "rct_dataset"
AUDIT_DIR = ROOT / "outputs" / "data_audit"

EXPECTED_WH = (640, 480)
SHORT_SEQ_MIN_FRAMES = 16
CATEGORY_OVERRIDES = {"070020": "Plastic_Rubber"}
EXCLUDE_LABELS = ("short_seq", "dup_first_frame", "resolution_mismatch", "no_force")
PAIR_BLOCKING = ("short_seq", "dup_first_frame", "resolution_mismatch")
FORCE_COLS = ("raw_fx", "raw_fy", "raw_fz")

_FRAME_RE = re.compile(
    r"^materials/material_(?P<mat>\d+)/tactile_data/position_(?P<pos>\d+)/sensor_(?P<sen>\d+)/"
    r"contact_frames/depth_(?P<z>\d+(?:\.\d+)?)\.png$"
)

MANIFEST_COLUMNS = [
    "frame_id", "frame_path", "background_path", "material_id", "category7", "position",
    "sensor", "sequence_id", "frame_idx", "z", "n_frames", "force_mag", "caption",
    "is_duplicate", "exclude_reason", "uniform5", "usable_pair", "usable_force",
]


def load_mat_to_cat(json_path: Path) -> dict[str, str]:
    """Same as RCT tools/splits/make_category_holdout_split.py::load_mat_to_cat."""
    lookup: dict[str, str] = {}
    for e in json.loads(Path(json_path).read_text()):
        for k in (e["id"], e["id_short"]):
            lookup[k] = e["top_category"]
    return lookup


def lookup_cat(mat_id: str, lookup: dict[str, str]) -> str | None:
    """Same as RCT lookup_cat: as-is, zfill(7), stripped of leading zeros."""
    if mat_id in lookup:
        return lookup[mat_id]
    z7 = mat_id.zfill(7)
    if z7 in lookup:
        return lookup[z7]
    stripped = mat_id.lstrip("0") or "0"
    return lookup.get(stripped)


def category7_for(mat_id: str, lookup: dict[str, str]) -> str | None:
    if mat_id in CATEGORY_OVERRIDES:
        return CATEGORY_OVERRIDES[mat_id]
    return lookup_cat(mat_id, lookup)


def png_size(path: Path) -> tuple[int, int]:
    with open(path, "rb") as fh:
        head = fh.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        raise ValueError(f"not a PNG: {path}")
    return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def uniform5_indices(n: int) -> np.ndarray:
    """round-half-up(np.linspace(0, n-1, 5)), unique (n<5 -> all frames)."""
    if n <= 0:
        return np.zeros(0, dtype=int)
    return np.unique(np.floor(np.linspace(0, n - 1, 5) + 0.5).astype(int))


def scan_frames(data_root: Path = DATA_ROOT) -> pd.DataFrame:
    rows = []
    for p in sorted((data_root / "materials").glob(
            "material_*/tactile_data/position_*/sensor_*/contact_frames/*.png")):
        rel = p.relative_to(data_root).as_posix()
        m = _FRAME_RE.match(rel)
        if m is None:
            raise ValueError(f"unexpected frame path: {rel}")
        rows.append({
            "relpath": rel,
            "material_id": m["mat"],
            "position": int(m["pos"]),
            "sensor": int(m["sen"]),
            "z_str": m["z"],
            "z": float(m["z"]),
        })
    return pd.DataFrame(rows)


def mark_duplicates(df: pd.DataFrame, md5_csv: Path, data_root: Path,
                    verify_md5: bool = True) -> tuple[pd.Series, list[dict]]:
    """D2: within each group of byte-identical frames spanning several sequences keep ONE
    original = the member whose sequence has the most frame files (tie -> larger sensor id,
    i.e. sensor_3 over sensor_1); all other members get is_duplicate=True.

    For the audit's 3 copied sensor_1 sequences (16 vs 16 frames) this keeps sensor_3;
    for the 5 single-frame sequences whose only frame equals a frame of a 16-frame sequence
    it marks the single frame.
    """
    md5 = pd.read_csv(md5_csv)
    md5 = md5.rename(columns={"frame_path": "relpath"})
    if set(md5.relpath) != set(df.relpath):
        raise ValueError("audit_frame_md5.csv does not cover exactly the scanned frames")
    d = df[["relpath", "sequence_id", "sensor"]].merge(md5, on="relpath")
    n_files = df.groupby("sequence_id").size()
    d["seq_n_files"] = d.sequence_id.map(n_files)
    dup = d[d.duplicated("md5", keep=False)].copy()
    if verify_md5:
        recomputed = dup.relpath.map(lambda r: md5_file(data_root / r))
        if not (recomputed == dup.md5).all():
            raise ValueError("md5 of duplicate candidates does not match audit_frame_md5.csv")
    flagged: set[str] = set()
    groups = []
    for h, g in dup.groupby("md5"):
        if g.sequence_id.nunique() < len(g):
            raise ValueError(f"duplicate frames inside one sequence: {h}")
        g = g.sort_values(["seq_n_files", "sensor"], ascending=[False, False])
        keep = g.iloc[0]
        copies = g.iloc[1:]
        flagged.update(copies.relpath)
        groups.append({"md5": h, "kept": keep.relpath, "flagged": list(copies.relpath)})
    return df.relpath.isin(flagged), groups


def build_manifest(data_root: Path = DATA_ROOT, md5_csv: Path = AUDIT_DIR / "audit_frame_md5.csv",
                   verify_md5: bool = True) -> tuple[pd.DataFrame, dict]:
    df = scan_frames(data_root)
    df["sequence_id"] = (df.material_id + "/p" + df.position.astype(str)
                         + "/s" + df.sensor.astype(str))
    info: dict = {}

    lookup = load_mat_to_cat(data_root / "material_categories.json")
    cats = {m: category7_for(m, lookup) for m in df.material_id.unique()}
    missing = sorted(m for m, c in cats.items() if c is None)
    if missing:
        raise ValueError(f"materials without category7: {missing}")
    df["category7"] = df.material_id.map(cats)
    info["category_overrides_applied"] = {
        m: c for m, c in CATEGORY_OVERRIDES.items() if m in cats}

    df["background_path"] = [
        str(data_root / f"materials/material_{m}/frame/sensor_{s}.png")
        for m, s in zip(df.material_id, df.sensor)]
    bg_missing = [p for p in df.background_path.unique() if not Path(p).is_file()]
    if bg_missing:
        raise FileNotFoundError(f"missing backgrounds: {bg_missing[:5]}")
    df["frame_path"] = [str(data_root / r) for r in df.relpath]
    df["frame_id"] = df.sequence_id + "/" + df.relpath.str.rsplit("/", n=1).str[-1]

    wh = [png_size(Path(p)) for p in df.frame_path]
    df["width"] = [w for w, _ in wh]
    df["height"] = [h for _, h in wh]

    df["is_int_name"] = ~df.z_str.str.contains(".", regex=False)
    same_z = df.duplicated(["sequence_id", "z"], keep=False)
    for sid, g in df[same_z].groupby("sequence_id"):
        if len(g) != 2 or g.is_int_name.sum() != 1:
            raise ValueError(f"unexpected same-z group in {sid}")
        zmax = df.loc[df.sequence_id == sid, "z"].max()
        if g.z.iloc[0] != zmax:
            raise ValueError(f"same-z pair not at first contact in {sid}")

    df = df.sort_values(["material_id", "position", "sensor", "z", "is_int_name"],
                        ascending=[True, True, True, False, True],
                        kind="mergesort").reset_index(drop=True)
    kept = ~(df.duplicated(["sequence_id", "z"], keep=False) & df.is_int_name)
    frame_idx = pd.Series(pd.NA, index=df.index, dtype="Int64")
    frame_idx[kept] = df[kept].groupby("sequence_id").cumcount().astype("int64")
    df["frame_idx"] = frame_idx
    df["n_frames"] = df.sequence_id.map(df[kept].groupby("sequence_id").size()).astype("int64")
    n_files = df.groupby("sequence_id").size()
    df["n_files"] = df.sequence_id.map(n_files).astype("int64")

    u5 = np.zeros(len(df), dtype=bool)
    for sid, g in df[kept].groupby("sequence_id"):
        idx = set(uniform5_indices(len(g)).tolist())
        sel = g.index[g.frame_idx.astype(int).isin(idx)]
        u5[sel] = True
    df["uniform5"] = u5

    fm = pd.read_csv(data_root / "force_metadata.csv", dtype={"material_id": str})
    fm["relpath"] = "materials/" + fm.depth_frame_path
    if fm.relpath.duplicated().any():
        raise ValueError("duplicate rows in force_metadata.csv")
    unknown = set(fm.relpath) - set(df.relpath)
    if unknown:
        raise ValueError(f"force rows without frame: {sorted(unknown)[:5]}")
    fm["force_mag"] = np.sqrt((fm[list(FORCE_COLS)] ** 2).sum(axis=1))
    df = df.merge(fm[["relpath", "force_mag"]], on="relpath", how="left")
    no_force = df.force_mag.isna()
    if len(df) != len(kept):
        raise ValueError("row count changed after force merge")

    cap = pd.concat([pd.read_csv(data_root / "train.csv"), pd.read_csv(data_root / "test.csv")])
    if cap.tactile.duplicated().any():
        raise ValueError("duplicate tactile rows in train/test csv")
    df["caption"] = df.relpath.map(cap.set_index("tactile").caption)
    if df.caption.isna().any():
        raise ValueError("frames without caption")

    df["is_duplicate"], dup_groups = mark_duplicates(df, md5_csv, data_root, verify_md5)
    info["duplicate_groups"] = dup_groups

    short = df.n_frames < SHORT_SEQ_MIN_FRAMES
    same_z = df.duplicated(["sequence_id", "z"], keep=False)
    dup_first = same_z & df.is_int_name
    bad_res = (df.width != EXPECTED_WH[0]) | (df.height != EXPECTED_WH[1])
    flags = {"short_seq": short, "dup_first_frame": dup_first,
             "resolution_mismatch": bad_res, "no_force": df.force_mag.isna()}
    reasons = []
    for i in range(len(df)):
        r = [lab for lab in EXCLUDE_LABELS if flags[lab].iat[i]]
        reasons.append(";".join(r) if r else pd.NA)
    df["exclude_reason"] = pd.Series(reasons, index=df.index, dtype="string")
    blocking = np.zeros(len(df), dtype=bool)
    for lab in PAIR_BLOCKING:
        blocking |= flags[lab].to_numpy()
    df["usable_pair"] = ~df.is_duplicate.to_numpy() & ~blocking
    df["usable_force"] = df.usable_pair & ~no_force.to_numpy()

    info["n_files_total"] = len(df)
    return df[MANIFEST_COLUMNS].copy(), info


def reason_mask(df: pd.DataFrame, label: str) -> pd.Series:
    """Rows whose exclude_reason contains ``label`` (exclude_reason is ';'-joined)."""
    return df.exclude_reason.fillna("").str.split(";").apply(lambda xs: label in xs)


def manifest_stats(df: pd.DataFrame) -> dict:
    def seqs(mask) -> int:
        return int(df.loc[mask, "sequence_id"].nunique())

    seq_tbl = df.drop_duplicates("sequence_id")
    dup_seq_all = df.groupby("sequence_id").is_duplicate.all()
    dup_seq_any = df.groupby("sequence_id").is_duplicate.any()
    up = df.usable_pair
    stats = {
        "n_frames": len(df),
        "n_sequences": int(df.sequence_id.nunique()),
        "n_materials": int(df.material_id.nunique()),
        "n_sensors": int(df.sensor.nunique()),
        "n_positions": int(df.position.nunique()),
        "category7_materials": {k: int(v) for k, v in
                                df.drop_duplicates("material_id").category7.value_counts().sort_index().items()},
        "exclude_reason": {
            lab: {"frames": int(reason_mask(df, lab).sum()), "sequences": seqs(reason_mask(df, lab))}
            for lab in EXCLUDE_LABELS},
        "exclude_reason_raw_value_counts": {str(k): int(v) for k, v in
                                            df.exclude_reason.value_counts(dropna=False).items()},
        "is_duplicate": {
            "frames": int(df.is_duplicate.sum()),
            "sequences_fully_duplicate": int(dup_seq_all.sum()),
            "sequences_fully_duplicate_ids": sorted(dup_seq_all[dup_seq_all].index.tolist()),
            "sequences_with_any_duplicate": int(dup_seq_any.sum()),
            "copied_multiframe_sequences": sorted(
                dup_seq_all[dup_seq_all & (df.groupby("sequence_id").size() > 1)].index.tolist()),
            "other_duplicate_frame_ids": sorted(df.frame_id[
                df.is_duplicate & ~df.sequence_id.isin(
                    dup_seq_all[dup_seq_all & (df.groupby("sequence_id").size() > 1)].index)
            ].tolist()),
        },
        "short_seq_ids": sorted(df.loc[reason_mask(df, "short_seq"), "sequence_id"].unique().tolist()),
        "resolution_mismatch_ids": sorted(
            df.loc[reason_mask(df, "resolution_mismatch"), "sequence_id"].unique().tolist()),
        "no_force_ids": sorted(df.loc[reason_mask(df, "no_force"), "sequence_id"].unique().tolist()),
        "n_frames_per_sequence_distribution": {int(k): int(v) for k, v in
                                               seq_tbl.n_frames.value_counts().sort_index().items()},
        "uniform5": {
            "frames_all": int(df.uniform5.sum()),
            "frames_usable_pair": int((df.uniform5 & up).sum()),
        },
        "usable_pair": {
            "frames": int(up.sum()),
            "sequences": seqs(up),
            "materials": int(df.loc[up, "material_id"].nunique()),
            "category7_materials": {k: int(v) for k, v in df[up].drop_duplicates("material_id")
                                    .category7.value_counts().sort_index().items()},
            "sequences_per_sensor": {int(k): int(v) for k, v in df[up].drop_duplicates("sequence_id")
                                     .sensor.value_counts().sort_index().items()},
            "min_sequences_per_material": int(df[up].groupby("material_id").sequence_id.nunique().min()),
        },
        "usable_force": {
            "frames": int(df.usable_force.sum()),
            "sequences": seqs(df.usable_force),
            "materials": int(df.loc[df.usable_force, "material_id"].nunique()),
        },
        "force_mag": {
            "definition": "sqrt(raw_fx^2 + raw_fy^2 + raw_fz^2) from force_metadata.csv, no baseline subtraction",
            "n_nonnull": int(df.force_mag.notna().sum()),
            "min": float(df.force_mag.min()),
            "median": float(df.force_mag.median()),
            "max": float(df.force_mag.max()),
        },
    }
    return stats
