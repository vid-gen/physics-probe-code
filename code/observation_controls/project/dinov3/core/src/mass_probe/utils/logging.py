"""Structured JSONL event logging plus standard ``logging`` configuration.

Every run appends machine-readable events to a ``.jsonl`` file (one JSON object
per line, always carrying an ISO-8601 UTC timestamp) so that progress, shard
completion and metrics can be re-read programmatically after the fact. Human
readable output goes through the standard library logger configured by
:func:`configure_logging`.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Union

__all__ = [
    "DEFAULT_LOG_FORMAT",
    "JsonlLogger",
    "configure_logging",
    "get_logger",
    "log_event",
    "utc_timestamp",
]

PathLike = Union[str, Path]

DEFAULT_LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DEFAULT_DATE_FORMAT: str = "%Y-%m-%dT%H:%M:%S%z"


def utc_timestamp() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def log_event(file: PathLike, event: str, **fields: Any) -> Dict[str, Any]:
    """Append one structured event to a JSONL log file.

    Args:
        file: Path to the ``.jsonl`` file; parent directories are created.
        event: Short event name, e.g. ``"run_start"`` or ``"shard_done"``.
        **fields: Arbitrary JSON-serializable payload. Reserved keys
            ``timestamp`` and ``event`` are filled in automatically; an
            explicit ``timestamp`` field overrides the generated one.

    Returns:
        The record that was written, so callers can also log or assert on it.
    """
    record: Dict[str, Any] = {"timestamp": utc_timestamp(), "event": event}
    record.update(fields)

    path = Path(file)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, default=str))
        handle.write("\n")
    return record


class JsonlLogger:
    """Small convenience wrapper binding a JSONL path and constant fields."""

    def __init__(self, file: PathLike, **constant_fields: Any) -> None:
        self.file = Path(file)
        self.constant_fields: Dict[str, Any] = dict(constant_fields)

    def log(self, event: str, **fields: Any) -> Dict[str, Any]:
        """Append one event, merging the logger's constant fields."""
        payload = dict(self.constant_fields)
        payload.update(fields)
        return log_event(self.file, event, **payload)

    def __repr__(self) -> str:
        return f"JsonlLogger(file={str(self.file)!r}, constant_fields={self.constant_fields!r})"


def configure_logging(
    level: Union[int, str] = "INFO",
    log_file: Optional[PathLike] = None,
    fmt: str = DEFAULT_LOG_FORMAT,
    datefmt: str = DEFAULT_DATE_FORMAT,
    force: bool = True,
) -> logging.Logger:
    """Configure the root logger for a run and return it.

    Args:
        level: Logging level as an int or a name such as ``"DEBUG"``.
        log_file: Optional path that additionally receives the same records.
        fmt: ``logging`` format string.
        datefmt: ``logging`` date format string.
        force: Replace handlers that were installed earlier (e.g. by a library).

    Returns:
        The configured root logger.
    """
    resolved_level = logging.getLevelName(level.upper()) if isinstance(level, str) else level
    if not isinstance(resolved_level, int):
        raise ValueError(f"Unknown logging level: {level!r}")

    formatter = logging.Formatter(fmt=fmt, datefmt=datefmt)
    handlers: list = [logging.StreamHandler(stream=sys.stderr)]
    if log_file is not None:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(path, encoding="utf-8"))
    for handler in handlers:
        handler.setFormatter(formatter)

    root = logging.getLogger()
    if force:
        for existing in list(root.handlers):
            root.removeHandler(existing)
    for handler in handlers:
        root.addHandler(handler)
    root.setLevel(resolved_level)
    return root


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Return a named logger (``mass_probe`` when ``name`` is omitted)."""
    return logging.getLogger(name if name else "mass_probe")
