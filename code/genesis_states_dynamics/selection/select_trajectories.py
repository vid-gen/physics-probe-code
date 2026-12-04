"""Rebuild the Genesis main-set selection from simulator state traces (NumPy, CPU)."""

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SEEDS = (91801, 91802, 91803)
SPLIT_COLUMNS = tuple(f"split_{seed}" for seed in SEEDS)
LIMITS = np.array([0.01, 0.02, 0.02])


@dataclass
class Trace:
    id: str
    task: str
    group: str
    branch: int
    splits: tuple
    time: np.ndarray
    states: np.ndarray


def read_inputs(path):
    collections = defaultdict(list)
    with np.load(path, allow_pickle=False) as data:
        ids = data["trajectory_id"].tolist()
        offsets, times, states = (data[key] for key in ("offsets", "time", "states"))
        metadata = [data[key].tolist() for key in ("task", "group", "branch", "original_splits", "collection")]
        if (len(ids) != len(set(ids)) or any(len(col) != len(ids) for col in metadata)
                or offsets.shape != (len(ids) + 1,) or offsets[0] != 0
                or offsets[-1] != len(times) or states.shape != (len(times), 9)
                or np.any(np.diff(offsets) < 2) or not np.isfinite(states).all()
                or not np.isfinite(times).all()):
            raise ValueError("Invalid trajectory index or state arrays")
        for i, (key, task, group, branch, splits, collection) in enumerate(zip(ids, *metadata)):
            sl = slice(offsets[i], offsets[i + 1])
            t = times[sl]
            if np.any(np.diff(t) <= 0):
                raise ValueError(f"Non-increasing timestamps for {key}")
            collections[collection].append(Trace(key, task, group, branch, tuple(splits), t - t[0], states[sl]))
    if set(collections) != {"candidate", "reference", "heldout"}:
        raise ValueError("Expected candidate, reference and heldout collections")
    return collections


def aligned(trace, times, fresh_check):
    # The main audit centered positions in float64; the held-out-angle check
    # centered the stored simulator floats before interpolation.
    values = trace.states.copy() if fresh_check else trace.states.astype(np.float64)
    values[:, :3] -= values[0, :3].copy()
    if np.array_equal(trace.time, times):
        return values.astype(np.float64, copy=False)
    return np.column_stack([np.interp(times, trace.time, column) for column in values.T])


def find_matches(candidates, references, *, fresh_check=False, within_collection=False):
    """Return (candidate ID, reference ID, three maximum vector distances) for every hit."""
    buckets = defaultdict(list)
    for index, ref in enumerate(references):
        buckets[ref.time.tobytes()].append((index, ref))

    matches = []
    grids = {}
    for index, candidate in enumerate(candidates):
        for ref_key, bucket in buckets.items():
            grid_key = (candidate.time.tobytes(), ref_key)
            if grid_key not in grids:
                ref_times = bucket[0][1].time
                end = min(candidate.time[-1], ref_times[-1])
                times = candidate.time[candidate.time <= end]
                if not fresh_check:
                    times = np.union1d(times, ref_times[ref_times <= end])
                values = np.stack([aligned(ref, times, fresh_check) for _, ref in bucket])
                grids[grid_key] = times, values
            times, reference_values = grids[grid_key]
            if fresh_check and len(times) < 16:
                continue
            delta = reference_values - aligned(candidate, times, fresh_check)
            # One maximum Euclidean distance per quantity across the full common interval.
            distances = np.linalg.norm(delta.reshape(len(bucket), len(times), 3, 3), axis=3).max(axis=1)
            for j in np.flatnonzero((distances < LIMITS).all(axis=1)):
                ref_index, ref = bucket[j]
                if not within_collection or ref_index < index:
                    matches.append((candidate.id, ref.id, distances[j]))
    return matches


def select(collections):
    original = collections["candidate"]
    references = collections["reference"]
    fresh = collections["heldout"]
    hits = find_matches(original, references)
    if (find_matches(fresh, original + references, fresh_check=True)
            or find_matches(fresh, fresh, fresh_check=True, within_collection=True)):
        raise ValueError("A held-out trajectory overlaps another trace")

    direct = defaultdict(list)
    for candidate_id, ref_id, distances in hits:
        direct[candidate_id].append((ref_id, distances))
    triggers = defaultdict(list)
    for trace in original:
        if trace.id in direct:
            triggers[(trace.task, trace.group)].append(trace.id)

    kept = []
    excluded = []
    for trace in original:
        group_hits = triggers.get((trace.task, trace.group))
        if not group_hits:
            kept.append(trace)
            continue
        excluded.append(dict(trajectory_id=trace.id, task=trace.task, group=trace.group, branch=trace.branch,
                             reason="direct_match" if trace.id in direct else "same_group",
                             triggering_trajectory_ids=";".join(group_hits),
                             direct_reference_ids=";".join(ref for ref, _ in direct.get(trace.id, []))))

    direction_groups = sorted({t.group for t in kept if t.task == "direction"})
    if len(direction_groups) != 24:
        raise ValueError(f"Expected 24 retained development angles, found {len(direction_groups)}")
    partitions = []
    for seed in SEEDS:
        ordered = np.random.default_rng(seed + 400).permutation(direction_groups)
        partitions.append({group: "train" if i < 16 else "val" for i, group in enumerate(ordered)})
    selected = []
    for cohort, traces in (("source", kept), ("fresh", fresh)):
        for trace in traces:
            splits = trace.splits
            if cohort == "fresh":
                splits = ("test",) * len(SEEDS)
            elif trace.task == "direction":
                splits = tuple(partition[trace.group] for partition in partitions)
            row = dict(trajectory_id=trace.id, episode_id=trace.id + "_camera_a_blue", source=cohort,
                       task=trace.task, group=trace.group, branch=trace.branch)
            row.update(zip(SPLIT_COLUMNS, splits))
            selected.append(row)
    return selected, excluded, hits


def verify_manifest(selected, path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = json.load(stream) if path.suffix.lower() == ".json" else list(csv.DictReader(stream))
    rows = [row for row in rows if row.get("subset", "main") == "main"]
    fields = ("episode_id", "task", "group", *SPLIT_COLUMNS)
    expected = {row["trajectory_id"]: tuple(row[key] for key in fields) for row in rows}
    actual = {row["trajectory_id"]: tuple(row[key] for key in fields) for row in selected}
    if len(expected) != len(rows) or len(actual) != len(selected) or expected != actual:
        raise ValueError(f"Selection differs from {path} (IDs, groups, or partition assignments)")


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=HERE / "selection_inputs.npz")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--verify-manifest", type=Path, help="Published SAMPLES.csv, GENESIS_SAMPLES.csv or locked JSON")
    args = parser.parse_args()
    selected, excluded, hits = select(read_inputs(args.inputs))
    if args.verify_manifest:
        verify_manifest(selected, args.verify_manifest)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "selected.csv", selected,
              ("trajectory_id", "episode_id", "source", "task", "group", "branch", *SPLIT_COLUMNS))
    write_csv(args.output_dir / "excluded.csv", excluded,
              ("trajectory_id", "task", "group", "branch", "reason", "triggering_trajectory_ids", "direct_reference_ids"))
    fields = ("trajectory_id", "reference_id", "max_position_m", "max_velocity_m_s", "max_angular_velocity_rad_s")
    write_csv(args.output_dir / "direct_matches.csv",
              (dict(zip(fields, (candidate, ref, *distances))) for candidate, ref, distances in hits), fields)
    print(f"{len(selected)} selected trajectories, {len(excluded)} excluded trajectories, {len(hits)} matching pairs")
    if args.verify_manifest:
        print("All selected IDs, groups, and three partition assignments match the published manifest.")


if __name__ == "__main__":
    main()
