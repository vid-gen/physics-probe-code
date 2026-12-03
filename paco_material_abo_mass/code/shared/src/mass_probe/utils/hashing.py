"""SHA-256 helpers for reproducible data, weight and config fingerprints.

Every artifact that a run depends on (dataset manifest, model weights, resolved
config) gets a stable content hash so that runs can be compared and re-created
exactly. Config hashing goes through a canonical JSON encoding, which makes the
digest insensitive to key order and to YAML formatting.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Union

__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "canonical_json",
    "sha256_bytes",
    "sha256_config",
    "sha256_file",
    "sha256_text",
    "short_hash",
]

DEFAULT_CHUNK_SIZE: int = 1 << 20

PathLike = Union[str, Path]


def sha256_bytes(data: bytes) -> str:
    """Return the hex SHA-256 digest of ``data``."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"sha256_bytes expects bytes-like data, got {type(data)!r}")
    return hashlib.sha256(bytes(data)).hexdigest()


def sha256_text(text: str, encoding: str = "utf-8") -> str:
    """Return the hex SHA-256 digest of ``text`` encoded with ``encoding``."""
    return sha256_bytes(text.encode(encoding))


def sha256_file(path: PathLike, chunk_size: int = DEFAULT_CHUNK_SIZE) -> str:
    """Return the hex SHA-256 digest of the file at ``path``.

    The file is streamed in ``chunk_size`` blocks so that multi-GB checkpoints
    and feature stores can be hashed without loading them into memory.
    """
    file_path = Path(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _to_plain_container(obj: Any, resolve: bool = True) -> Any:
    """Convert OmegaConf containers (and other objects) to plain Python data."""
    try:
        from omegaconf import DictConfig, ListConfig, OmegaConf

        if isinstance(obj, (DictConfig, ListConfig)):
            try:
                return OmegaConf.to_container(obj, resolve=resolve)
            except Exception:
                return OmegaConf.to_container(obj, resolve=False)
    except ImportError:
        pass
    return obj


def canonical_json(obj: Any, resolve: bool = True) -> str:
    """Serialize ``obj`` to a canonical JSON string.

    Keys are sorted, whitespace is stripped and non-ASCII characters are
    escaped, so two structurally equal configs always produce the same string
    regardless of key order or source formatting.
    """
    plain = _to_plain_container(obj, resolve=resolve)
    return json.dumps(
        plain,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    )


def sha256_config(cfg: Union[Mapping[str, Any], Any], resolve: bool = True) -> str:
    """Return the hex SHA-256 digest of a config (``dict`` or ``DictConfig``).

    The config is first normalized to canonical JSON, hence the digest is
    insensitive to key ordering and YAML formatting but sensitive to every
    value.
    """
    return sha256_text(canonical_json(cfg, resolve=resolve))


def short_hash(digest: str, length: int = 12) -> str:
    """Return the first ``length`` characters of a hex digest."""
    if length <= 0:
        raise ValueError(f"length must be positive, got {length}")
    return digest[:length]
