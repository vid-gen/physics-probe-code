"""Separated random streams and global seeding (execution plan section 13.2).

A single ``master_seed`` is expanded into independent, named streams so that,
for example, changing the number of bootstrap repetitions cannot silently
change the data split or the rendered appearance. Stream seeds are derived
deterministically with SHA-256, never by adding small offsets and never from
semantically meaningful indices such as ``mass_level_index``.
"""

from __future__ import annotations

import hashlib
import os
import random
from typing import Dict, Optional, Sequence

__all__ = [
    "SEED_MODULUS",
    "SEED_STREAMS",
    "STREAM_APPEARANCE",
    "STREAM_BOOTSTRAP",
    "STREAM_PHYSICS",
    "STREAM_PROBE",
    "STREAM_RENDER",
    "STREAM_SPLIT",
    "derive_seed",
    "derive_all_seeds",
    "seed_everything",
]

STREAM_SPLIT: str = "split"
STREAM_PHYSICS: str = "physics"
STREAM_APPEARANCE: str = "appearance"
STREAM_RENDER: str = "render"
STREAM_PROBE: str = "probe"
STREAM_BOOTSTRAP: str = "bootstrap"

SEED_STREAMS: Sequence[str] = (
    STREAM_SPLIT,
    STREAM_PHYSICS,
    STREAM_APPEARANCE,
    STREAM_RENDER,
    STREAM_PROBE,
    STREAM_BOOTSTRAP,
)

SEED_MODULUS: int = 2**31


def derive_seed(master_seed: int, stream: str) -> int:
    """Derive the seed of a named random ``stream`` from ``master_seed``.

    The derivation is ``sha256(f"{master_seed}:{stream}") mod 2**31``: fully
    deterministic, stable across processes and Python versions, and with no
    exploitable correlation between streams.
    """
    if not isinstance(master_seed, int) or isinstance(master_seed, bool):
        raise TypeError(f"master_seed must be an int, got {type(master_seed)!r}")
    if not stream:
        raise ValueError("stream name must be a non-empty string")
    payload = f"{master_seed}:{stream}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest, byteorder="big") % SEED_MODULUS


def derive_all_seeds(master_seed: int, streams: Optional[Sequence[str]] = None) -> Dict[str, int]:
    """Return ``{stream_name: derived_seed}`` for all canonical streams."""
    names = SEED_STREAMS if streams is None else streams
    return {name: derive_seed(master_seed, name) for name in names}


def seed_everything(seed: int, deterministic_torch: bool = False) -> int:
    """Seed ``random``, ``numpy`` and (if importable) ``torch``.

    Args:
        seed: The seed to apply. Usually a value returned by
            :func:`derive_seed`, not the raw master seed.
        deterministic_torch: If True, also request deterministic cuDNN
            algorithms (slower, but bit-reproducible on the same hardware).

    Returns:
        The seed that was applied, for convenient logging.
    """
    seed = int(seed) % SEED_MODULUS
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

    return seed
