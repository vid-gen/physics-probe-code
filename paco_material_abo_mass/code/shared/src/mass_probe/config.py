"""Config loading, deterministic run IDs and run-directory provenance.

Three guarantees this module is responsible for (execution plan sections 14.3
and 18/Stage 0):

1. a config can be loaded from YAML and overridden from the command line;
2. the run ID is a deterministic function of the *resolved* config content, so
   the same config always maps to the same run directory;
3. every run directory records the resolved config, the git commit, the frozen
   pip environment, the timestamp and the hostname.
"""

from __future__ import annotations

import platform
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from omegaconf import DictConfig, ListConfig, OmegaConf

from mass_probe.utils.hashing import sha256_config, short_hash
from mass_probe.utils.io import ensure_dir, write_json, write_yaml
from mass_probe.utils.logging import utc_timestamp

__all__ = [
    "RUN_ID_HASH_LENGTH",
    "config_hash",
    "load_config",
    "make_run_id",
    "repo_root",
    "resolve_config",
    "write_run_metadata",
]

PathLike = Union[str, Path]

RUN_ID_HASH_LENGTH: int = 12

_GIT_TIMEOUT_S: float = 30.0
_PIP_TIMEOUT_S: float = 300.0
_NAME_KEYS: Sequence[str] = ("experiment_name", "run_name", "name")


def repo_root() -> Path:
    """Return the repository root (the parent of ``src/``)."""
    return Path(__file__).resolve().parents[2]


def load_config(path: PathLike, overrides: Optional[List[str]] = None) -> DictConfig:
    """Load a YAML config and apply ``key=value`` command-line overrides.

    Args:
        path: Path to the YAML config file.
        overrides: Optional dotlist overrides such as
            ``["seed=123", "model.name=dinov3_vitb16"]``. Later entries win
            over earlier ones, and all of them win over the file.

    Returns:
        The merged :class:`~omegaconf.DictConfig`.
    """
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    cfg = OmegaConf.load(config_path)
    if not isinstance(cfg, DictConfig):
        raise TypeError(f"Config root must be a mapping, got {type(cfg)!r}: {config_path}")

    if overrides:
        cli_cfg = OmegaConf.from_dotlist(list(overrides))
        cfg = OmegaConf.merge(cfg, cli_cfg)

    OmegaConf.set_struct(cfg, False)
    cfg["_config_path_"] = str(config_path.resolve())
    return cfg


def resolve_config(cfg: Union[DictConfig, Dict[str, Any]], drop_private: bool = True) -> Dict[str, Any]:
    """Return the config as a plain, fully resolved dictionary.

    Keys starting and ending with ``_`` (e.g. ``_config_path_``) are treated as
    provenance metadata and dropped by default so that loading the same config
    from a different absolute path does not change the run ID.
    """
    if isinstance(cfg, (DictConfig, ListConfig)):
        try:
            container = OmegaConf.to_container(cfg, resolve=True)
        except Exception:
            container = OmegaConf.to_container(cfg, resolve=False)
    else:
        container = dict(cfg)

    if not isinstance(container, dict):
        raise TypeError(f"Config must resolve to a mapping, got {type(container)!r}")

    plain: Dict[str, Any] = {str(k): v for k, v in container.items()}
    if drop_private:
        plain = {k: v for k, v in plain.items() if not (k.startswith("_") and k.endswith("_"))}
    return plain


def config_hash(cfg: Union[DictConfig, Dict[str, Any]]) -> str:
    """Return the full SHA-256 digest of the canonicalized config."""
    return sha256_config(resolve_config(cfg))


def _config_name(cfg: Dict[str, Any]) -> str:
    for key in _NAME_KEYS:
        value = cfg.get(key)
        if isinstance(value, str) and value.strip():
            return _sanitize(value.strip())
    return "run"


def _sanitize(name: str) -> str:
    return "".join(char if (char.isalnum() or char in "._-") else "-" for char in name)


def make_run_id(cfg: Union[DictConfig, Dict[str, Any]], hash_length: int = RUN_ID_HASH_LENGTH) -> str:
    """Build a deterministic run ID: ``<config-hash-prefix>_<experiment-name>``.

    The ID depends only on the resolved config content, so re-running the same
    config reuses the same run directory, and changing any field produces a new
    one.
    """
    plain = resolve_config(cfg)
    digest = sha256_config(plain)
    return f"{short_hash(digest, hash_length)}_{_config_name(plain)}"


def _git_commit(cwd: Optional[PathLike] = None) -> str:
    """Return the current git commit of the repository, or ``"unknown"``."""
    directory = Path(cwd) if cwd is not None else repo_root()
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(directory),
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    commit = result.stdout.strip()
    return commit if result.returncode == 0 and commit else "unknown"


def _git_is_dirty(cwd: Optional[PathLike] = None) -> Optional[bool]:
    """Return True/False for a dirty working tree, or None if git is unusable."""
    directory = Path(cwd) if cwd is not None else repo_root()
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(directory),
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return bool(result.stdout.strip())


def _pip_freeze() -> str:
    """Return ``pip freeze`` output for the current interpreter, or a marker."""
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            capture_output=True,
            text=True,
            timeout=_PIP_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if result.returncode != 0:
        return "unknown"
    return result.stdout


def write_run_metadata(
    run_dir: PathLike,
    cfg: Union[DictConfig, Dict[str, Any]],
    include_pip_freeze: bool = True,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Write the provenance of one run into ``run_dir``.

    Creates:
        ``config.yaml``       - the fully resolved config
        ``requirements.lock`` - ``pip freeze`` of the active interpreter
        ``run_metadata.json`` - run ID, config hash, git commit, timestamp,
                                hostname, interpreter and platform info

    Returns:
        The metadata dictionary that was written.
    """
    directory = ensure_dir(run_dir)
    plain_cfg = resolve_config(cfg)
    digest = sha256_config(plain_cfg)
    run_id = make_run_id(plain_cfg)

    config_file = directory / "config.yaml"
    write_yaml(config_file, plain_cfg, resolve=True)

    requirements_file: Optional[Path] = None
    if include_pip_freeze:
        requirements_file = directory / "requirements.lock"
        requirements_file.write_text(_pip_freeze(), encoding="utf-8")

    metadata: Dict[str, Any] = {
        "run_id": run_id,
        "config_sha256": digest,
        "config_path": str(config_file),
        "source_config_path": (
            str(cfg.get("_config_path_")) if isinstance(cfg, DictConfig) and "_config_path_" in cfg else None
        ),
        "git_commit": _git_commit(),
        "git_dirty": _git_is_dirty(),
        "repo_root": str(repo_root()),
        "timestamp": utc_timestamp(),
        "hostname": socket.gethostname(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "requirements_lock": str(requirements_file) if requirements_file is not None else None,
    }
    if extra:
        metadata.update(extra)

    write_json(directory / "run_metadata.json", metadata, indent=2, sort_keys=True)
    return metadata
