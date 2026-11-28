"""Project root resolution (new-server path alignment, diffusion plan v1.1 S1).

``PROJECT_ROOT`` defaults to the old-server root ``/scratch/<user_id>`` so the
behaviour on the old machine is unchanged; set ``MASS_PROBE_ROOT`` to override.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT: Path = Path(os.environ.get("MASS_PROBE_ROOT", "/scratch/<user_id>"))
HF_HUB_DIR: Path = PROJECT_ROOT / "cache" / "hf" / "hub"
MS_MODELS_DIR: Path = PROJECT_ROOT / "cache" / "hf" / "modelscope" / "models"


def hf_snapshot(repo_dirname: str, default_commit: str) -> str:
    """Local HF snapshot dir for ``models--org--name``.

    Returns the ``default_commit`` snapshot if it exists (or if nothing is
    downloaded), otherwise the commit in ``refs/main`` or the only snapshot.
    """
    snaps = HF_HUB_DIR / repo_dirname / "snapshots"
    if (snaps / default_commit).is_dir() or not snaps.is_dir():
        return str(snaps / default_commit)
    ref = HF_HUB_DIR / repo_dirname / "refs" / "main"
    if ref.is_file():
        cand = snaps / ref.read_text().strip()
        if cand.is_dir():
            return str(cand)
    dirs = sorted(p for p in snaps.iterdir() if p.is_dir())
    return str(dirs[0]) if len(dirs) == 1 else str(snaps / default_commit)


LEGACY_ROOT = "/scratch/<user_id>"


def remap_legacy_path(path: str) -> str:
    """Map an absolute old-server path stored in a manifest onto ``PROJECT_ROOT``.

    Identity when ``PROJECT_ROOT`` is the legacy root or the path does not start
    with it (manifests themselves are never modified).
    """
    s = str(path)
    if s.startswith(LEGACY_ROOT + "/") and str(PROJECT_ROOT) != LEGACY_ROOT:
        return str(PROJECT_ROOT) + s[len(LEGACY_ROOT):]
    return s
