"""Frozen outer splits and grouped, stratified inner selection."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


@dataclass(frozen=True)
class Candidate:
    head: str
    layer: int
    sigma: int
    pool: str
    hidden_dim: int = 256
    dropout: float = .4
    pca: bool = False
    l2_C: float = 1.

    def to_dict(self):
        return asdict(self)

    @property
    def key(self):
        import json
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))


def candidate_grid(store, head, fixed_sigma=None):
    """All frozen layers/sigmas/pools/configurations; no budget pruning."""
    layers, sigmas = range(len(store.layers)), range(len(store.sigmas))
    if fixed_sigma is not None:
        sigmas = [int(fixed_sigma)]
    pools = ("global",) if not hasattr(store, "shape_grid") else ("global", "grid4")
    dimensions = (False, True) if store.dimension >= 2048 else (False,)
    if head == "R0":
        settings = [(256, .4, c) for c in (.01, .1, 1., 10., 100.)]
    else:
        settings = [(h, d, 1.) for h in (128, 256) for d in (.3, .5)]
        if head == "R1":
            settings.append((256, .4, 1.))
    return [Candidate(head, l, s, p, h, d, pca, c)
            for l in layers for s in sigmas for p in pools
            for pca in dimensions for h, d, c in settings]


def screening_grid(store, fixed_sigma=None, global_only=False):
    """§14 stage 1: one quick logistic fit per layer/sigma/pool, C=1.

    PCA is a training-fold operation, fixed on for D>=2048. The no-PCA
    comparison is a diagnostic of the selected configuration, not a search.
    """
    sigmas = range(len(store.sigmas)) if fixed_sigma is None else [int(fixed_sigma)]
    pools = ("global",) if global_only or not hasattr(store, "shape_grid") else ("global", "grid4")
    return [Candidate("R0", layer, sigma, pool, pca=store.dimension >= 2048)
            for layer in range(len(store.layers)) for sigma in sigmas for pool in pools]


def refinement_grid(shortlist):
    """§14 stage 2: three feature combinations × four R2-LSE settings."""
    return [replace(candidate, head="R2-LSE", hidden_dim=hidden, dropout=dropout, l2_C=1.)
            for candidate in shortlist for hidden in (128, 256) for dropout in (.3, .5)]


def inherited_candidate(selected, head):
    if head == "R0":
        return replace(selected, head="R0", hidden_dim=256, dropout=.4, l2_C=1.)
    return replace(selected, head=head)


def inner_folds(frame, seed=0, n_splits=4, group_column="group_key"):
    if frame[group_column].nunique() < n_splits:
        raise ValueError(f"need at least {n_splits} independent inner groups")
    strata = frame.law.astype(str) + "|" + frame.label.astype(str)
    groups = frame[group_column].astype(str).str.casefold()
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for train, valid in splitter.split(np.zeros(len(frame)), strata, groups):
        if set(groups.iloc[train]) & set(groups.iloc[valid]):
            raise AssertionError("inner group leakage")
        if frame.iloc[train].label.nunique() != 2 or frame.iloc[valid].label.nunique() != 2:
            raise ValueError("inner fold lacks one label class")
        folds.append((train, valid))
    return folds


def frozen_folds(frame, splits, split_name, group_column="group_key", allow_group_overlap=False,
                 require_partition=True):
    """Resolve IDs while rejecting leakage, lost clips, duplicates, and Debug."""
    if (frame.subset.str.casefold() == "debug").any():
        raise ValueError("Debug is prohibited in probe CV")
    entries = splits.get("splits", splits)[split_name]
    lookup = {clip: i for i, clip in enumerate(frame.clip_id)}
    all_ids = set(lookup)
    test_seen = []
    resolved = []
    for entry in entries:
        train_ids, test_ids = entry["train"], entry["test"]
        if len(set(train_ids)) != len(train_ids) or len(set(test_ids)) != len(test_ids):
            raise ValueError("frozen fold contains duplicate IDs")
        if set(train_ids) & set(test_ids) or set(train_ids) | set(test_ids) != all_ids:
            raise ValueError("frozen fold does not partition the independent dataset")
        train, test = np.array([lookup[x] for x in train_ids]), np.array([lookup[x] for x in test_ids])
        if not allow_group_overlap:
            left = set(frame.iloc[train][group_column].astype(str).str.casefold())
            right = set(frame.iloc[test][group_column].astype(str).str.casefold())
            if left & right:
                raise ValueError(f"outer group leakage in {split_name}, fold {entry.get('fold')}")
        if frame.iloc[train].label.nunique() != 2 or frame.iloc[test].label.nunique() != 2:
            raise ValueError("outer fold lacks one label class")
        test_seen.extend(test_ids)
        resolved.append((int(entry.get("fold", len(resolved))), train, test))
    if require_partition and (len(test_seen) != len(frame) or set(test_seen) != all_ids):
        raise ValueError("frozen outer test folds must cover every clip exactly once")
    return resolved


def dataset_identity_folds(frame, splits):
    """Merge frozen seed-0 folds by fold number, preserving each dataset's groups."""
    if set(frame.dataset.unique()) != {"intphys_dev", "intphys2"}:
        raise ValueError("dataset identity requires both training datasets")
    entries = {}
    for dataset, part in frame.groupby("dataset", sort=True):
        part = part.reset_index(drop=True)
        folds = frozen_folds(part, splits, f"{dataset}/sgkf5_seed0")
        if len(folds) != 5:
            raise ValueError("dataset identity requires five frozen outer folds")
        for fold, train, test in folds:
            entry = entries.setdefault(fold, {"fold": fold, "train": [], "test": []})
            entry["train"].extend(part.iloc[train].clip_id.tolist())
            entry["test"].extend(part.iloc[test].clip_id.tolist())
    if len(entries) != 5:
        raise ValueError("dataset frozen folds have mismatching fold IDs")
    identity = frame.copy()
    identity["label"] = (identity.dataset == "intphys2").astype(int)
    merged = {"dataset_identity/sgkf5_seed0": [entries[k] for k in sorted(entries)]}
    return frozen_folds(identity, merged, "dataset_identity/sgkf5_seed0"), merged
