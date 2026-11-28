"""Deterministic controls. Labels and metadata are never probe inputs."""
from __future__ import annotations

import hashlib
import numpy as np

FEATURE_CONTROLS = ("C2", "C3", "C4_front", "C4_back")


def stable_seed(seed, identifier):
    digest = hashlib.sha256(f"{int(seed)}:{identifier}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def shuffle_quad_labels(frame, seed=0):
    """Shuffle two possible/two impossible labels independently within each quad."""
    result = frame.copy()
    for quad, indices in result.groupby("quad_id", sort=False).groups.items():
        rng = np.random.default_rng(stable_seed(seed, quad))
        result.loc[indices, "label"] = rng.permutation(result.loc[indices, "label"].to_numpy())
    return result


def transform_features(features, control="main", seed=0, clip_ids=None):
    if control in {"main", "C1", "C9", "LOCO", "C5_gray32", "C5_frame_difference"} or control.startswith("H3_sigma_"):
        return features
    length = features.shape[1]
    if control == "C2":
        return features[:, length // 2:length // 2 + 1]
    if control == "C4_front":
        return features[:, :max(1, length // 2)]
    if control == "C4_back":
        return features[:, length // 2:]
    if control == "C3":
        if clip_ids is None or len(clip_ids) != len(features):
            raise ValueError("C3 needs clip IDs for reproducible per-clip shuffling")
        import torch
        if isinstance(features, torch.Tensor):
            permutations = np.stack([np.random.default_rng(stable_seed(seed, clip)).permutation(length)
                                     for clip in clip_ids])
            columns = torch.as_tensor(permutations, device=features.device, dtype=torch.long)
            rows = torch.arange(len(features), device=features.device)[:, None]
            return features[rows, columns]
        result = features.copy()
        for i, clip in enumerate(clip_ids):
            permutation = np.random.default_rng(stable_seed(seed, clip)).permutation(length)
            result[i] = features[i, permutation]
        return result
    raise ValueError(f"unsupported feature control {control}")


def center_quad_predictions(frame):
    """C8 uses only held-out scores for relative quad evaluation, never labels."""
    result = frame.copy()
    keys = [key for key in ("dataset", "head", "seed", "quad_id") if key in result]
    result["logit"] -= result.groupby(keys)["logit"].transform("mean")
    result["threshold"] = 0.0
    result["control"] = "C8"
    return result
