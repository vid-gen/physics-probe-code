"""Thin, dependency-light wrappers around the file formats used by the project.

JSON for run metadata, JSONL for structured event logs, YAML (via OmegaConf)
for configs, and Parquet (via pandas/pyarrow) for manifests, predictions and
metrics tables. Every writer creates the parent directory and writes atomically
enough for a single-writer HPC workflow.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Sequence, Union

if TYPE_CHECKING:
    import pandas as pd
    from omegaconf import DictConfig

__all__ = [
    "ensure_dir",
    "read_json",
    "read_jsonl",
    "read_parquet",
    "read_yaml",
    "write_json",
    "write_jsonl",
    "write_parquet",
    "write_yaml",
]

PathLike = Union[str, Path]


def ensure_dir(path: PathLike) -> Path:
    """Create the directory at ``path`` (including parents) and return it."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _ensure_parent(path: PathLike) -> Path:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    return file_path


def read_json(path: PathLike) -> Any:
    """Load a JSON document."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: PathLike, obj: Any, indent: int = 2, sort_keys: bool = False) -> Path:
    """Write ``obj`` as UTF-8 JSON, creating parent directories as needed."""
    file_path = _ensure_parent(path)
    with file_path.open("w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=indent, sort_keys=sort_keys, ensure_ascii=False, default=str)
        handle.write("\n")
    return file_path


def read_jsonl(path: PathLike) -> List[Any]:
    """Load a JSON-lines file into a list, skipping blank lines."""
    records: List[Any] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(path: PathLike, records: Iterable[Any], append: bool = False) -> Path:
    """Write an iterable of JSON-serializable records, one per line."""
    file_path = _ensure_parent(path)
    mode = "a" if append else "w"
    with file_path.open(mode, encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, default=str))
            handle.write("\n")
    return file_path


def read_yaml(path: PathLike) -> "DictConfig":
    """Load a YAML file as an OmegaConf container."""
    from omegaconf import OmegaConf

    return OmegaConf.load(Path(path))


def write_yaml(path: PathLike, cfg: Any, resolve: bool = True) -> Path:
    """Write a config (``dict`` or OmegaConf container) as YAML.

    ``resolve=True`` freezes interpolations into literal values, which is what
    a run directory should record.
    """
    from omegaconf import OmegaConf

    file_path = _ensure_parent(path)
    container = cfg if OmegaConf.is_config(cfg) else OmegaConf.create(cfg)
    try:
        text = OmegaConf.to_yaml(container, resolve=resolve)
    except Exception:
        text = OmegaConf.to_yaml(container, resolve=False)
    file_path.write_text(text, encoding="utf-8")
    return file_path


def read_parquet(path: PathLike, columns: Optional[Sequence[str]] = None) -> "pd.DataFrame":
    """Read a Parquet file into a pandas DataFrame."""
    import pandas as pd

    cols = list(columns) if columns is not None else None
    return pd.read_parquet(Path(path), columns=cols, engine="pyarrow")


def write_parquet(
    path: PathLike,
    df: Union["pd.DataFrame", Sequence[Dict[str, Any]]],
    index: bool = False,
    compression: str = "snappy",
) -> Path:
    """Write a DataFrame (or a sequence of row dicts) to Parquet."""
    import pandas as pd

    file_path = _ensure_parent(path)
    frame = df if isinstance(df, pd.DataFrame) else pd.DataFrame(list(df))
    frame.to_parquet(file_path, index=index, engine="pyarrow", compression=compression)
    return file_path
