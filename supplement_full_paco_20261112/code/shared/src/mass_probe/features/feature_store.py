"""Sharded Zarr feature store for pooled object representations (plan 14.2).

Layout, following the plan's example::

    features/{dataset}/{model}/
        index.parquet      # feature_row -> manifest row_id (the alignment contract)
        store_metadata.json
        shards.jsonl       # per-shard row range, shape, NaN/Inf counts
        primary.zarr/
            L01/
                target_mask        [N, D] float16
                cls                [N, D] float16
                global_patch_mean  [N, D] float16
                background_mask    [N, D] float16
            L03/ ...

Only **pooled** vectors are stored, never full patch grids (plan 14.2), and
always as ``float16``; probes upcast to ``float32`` at fit time.

The single invariant everything else depends on is **row alignment**: feature
row ``i`` is manifest row ``index.parquet.row_id[i]``, and the rows are written
in strictly increasing ``row_id`` order.  :class:`FeatureStore` re-checks that
on open (:meth:`FeatureStore.check_alignment`) and
:func:`mass_probe.features.extract_movi.verify_store` re-extracts a random
subset of rows from the raw pixels and compares them against the stored values,
so a mis-ordered write cannot survive to the probe stage.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Sequence, Union

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

__all__ = [
    "DEFAULT_CHUNK_ROWS",
    "STORED_DTYPE",
    "FeatureStore",
    "FeatureStoreWriter",
]

PathLike = Union[str, Path]

STORED_DTYPE = np.float16
DEFAULT_CHUNK_ROWS: int = 512


class FeatureStoreWriter:
    """Create a feature store and stream shards of rows into it.

    Args:
        path: Store directory (created).
        n_rows: Total number of feature rows (known in advance from the
            manifest, which is what makes the alignment checkable).
        embed_dim: Feature dimension ``D``.
        layer_names: Report names, e.g. ``["L01", "L03", ...]``.
        representations: Representation names stored per layer.
        chunk_rows: Zarr chunk size along the row axis.
        overwrite: Replace an existing store instead of failing.
    """

    def __init__(
        self,
        path: PathLike,
        n_rows: int,
        embed_dim: int,
        layer_names: Sequence[str],
        representations: Sequence[str],
        chunk_rows: int = DEFAULT_CHUNK_ROWS,
        overwrite: bool = False,
    ) -> None:
        import zarr

        self.path = Path(path)
        if self.path.exists() and not overwrite:
            raise FileExistsError(f"feature store already exists: {self.path} (pass overwrite=True to replace)")
        self.path.mkdir(parents=True, exist_ok=True)

        self.n_rows = int(n_rows)
        self.embed_dim = int(embed_dim)
        self.layer_names = list(layer_names)
        self.representations = list(representations)
        self.zarr_path = self.path / "primary.zarr"
        self.shard_log = self.path / "shards.jsonl"
        if self.shard_log.exists():
            self.shard_log.unlink()

        root = zarr.open(str(self.zarr_path), mode="w")
        chunks = (min(int(chunk_rows), max(1, self.n_rows)), self.embed_dim)
        for layer in self.layer_names:
            group = root.create_group(layer)
            for representation in self.representations:
                group.create_dataset(
                    representation,
                    shape=(self.n_rows, self.embed_dim),
                    chunks=chunks,
                    dtype=STORED_DTYPE,
                    fill_value=np.nan,
                )
        self._root = root
        self._written = 0
        self._nan_counts: Dict[str, int] = {}
        self._inf_counts: Dict[str, int] = {}

    def write_shard(
        self,
        start_row: int,
        arrays: Dict[str, Dict[str, np.ndarray]],
        row_ids: Sequence[int],
        shard_index: int,
    ) -> Dict[str, Any]:
        """Write one shard and record its NaN/Inf statistics.

        Args:
            start_row: First feature row of the shard.
            arrays: ``{layer_name: {representation: [n, D] array}}``.
            row_ids: Manifest ``row_id`` of each row in the shard (logged so a
                shard can be traced back without re-reading ``index.parquet``).
            shard_index: Sequential shard number, for the log.

        Returns:
            The record appended to ``shards.jsonl``.
        """
        n_shard = len(row_ids)
        record: Dict[str, Any] = {
            "shard_index": int(shard_index),
            "row_start": int(start_row),
            "row_end": int(start_row + n_shard),
            "n_rows": int(n_shard),
            "row_id_start": int(row_ids[0]) if n_shard else None,
            "row_id_end": int(row_ids[-1]) if n_shard else None,
            "shape": [int(n_shard), int(self.embed_dim)],
            "nan_counts": {},
            "inf_counts": {},
        }
        for layer in self.layer_names:
            for representation in self.representations:
                block = np.asarray(arrays[layer][representation])
                if block.shape != (n_shard, self.embed_dim):
                    raise ValueError(
                        f"{layer}/{representation}: expected shape {(n_shard, self.embed_dim)}, got {block.shape}"
                    )
                stored = block.astype(STORED_DTYPE)
                self._root[layer][representation][start_row : start_row + n_shard] = stored
                key = f"{layer}/{representation}"
                n_nan = int(np.isnan(stored).sum())
                n_inf = int(np.isinf(stored).sum())
                self._nan_counts[key] = self._nan_counts.get(key, 0) + n_nan
                self._inf_counts[key] = self._inf_counts.get(key, 0) + n_inf
                if n_nan:
                    record["nan_counts"][key] = n_nan
                if n_inf:
                    record["inf_counts"][key] = n_inf
        self._written += n_shard
        with self.shard_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        return record

    def finalize(
        self,
        index: "pd.DataFrame",
        metadata: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Write ``index.parquet`` + ``store_metadata.json`` and close the store.

        Raises:
            ValueError: If fewer (or more) rows were written than announced, or
                if the index length disagrees -- both are alignment breaks.
        """
        from mass_probe.utils.io import write_parquet

        if self._written != self.n_rows:
            raise ValueError(f"wrote {self._written} rows but the store was sized for {self.n_rows}")
        if len(index) != self.n_rows:
            raise ValueError(f"index has {len(index)} rows but the store holds {self.n_rows}")
        write_parquet(self.path / "index.parquet", index)

        full = dict(metadata)
        full.update(
            {
                "n_rows": self.n_rows,
                "embed_dim": self.embed_dim,
                "layer_names": self.layer_names,
                "representations": self.representations,
                "stored_dtype": str(np.dtype(STORED_DTYPE)),
                "nan_counts": self._nan_counts,
                "inf_counts": self._inf_counts,
                "total_nan": int(sum(self._nan_counts.values())),
                "total_inf": int(sum(self._inf_counts.values())),
                "zarr_path": str(self.zarr_path),
                "shard_log": str(self.shard_log),
            }
        )
        (self.path / "store_metadata.json").write_text(json.dumps(full, indent=2, sort_keys=True), encoding="utf-8")
        return full


class FeatureStore:
    """Read-only view of a :class:`FeatureStoreWriter` output."""

    def __init__(self, path: PathLike) -> None:
        import zarr

        from mass_probe.utils.io import read_parquet

        self.path = Path(path)
        metadata_path = self.path / "store_metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"not a feature store (no store_metadata.json): {self.path}")
        self.metadata: Dict[str, Any] = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.index = read_parquet(self.path / "index.parquet")
        self._root = zarr.open(str(self.path / "primary.zarr"), mode="r")
        self.layer_names: List[str] = list(self.metadata["layer_names"])
        self.representations: List[str] = list(self.metadata["representations"])
        self.embed_dim: int = int(self.metadata["embed_dim"])
        self._row_of: Dict[int, int] = {
            int(row_id): position for position, row_id in enumerate(self.index["row_id"].to_numpy())
        }

    def check_alignment(self) -> Dict[str, Any]:
        """Verify the index is strictly increasing in ``row_id`` and complete."""
        row_ids = np.asarray(self.index["row_id"], dtype=np.int64)
        strictly_increasing = bool(np.all(np.diff(row_ids) > 0)) if row_ids.size > 1 else True
        report = {
            "n_rows": int(row_ids.size),
            "n_rows_metadata": int(self.metadata["n_rows"]),
            "row_ids_strictly_increasing": strictly_increasing,
            "row_ids_unique": bool(np.unique(row_ids).size == row_ids.size),
            "n_rows_matches_metadata": bool(row_ids.size == int(self.metadata["n_rows"])),
        }
        report["ok"] = bool(
            report["row_ids_strictly_increasing"]
            and report["row_ids_unique"]
            and report["n_rows_matches_metadata"]
        )
        return report

    def feature_rows_for(self, row_ids: Iterable[int]) -> np.ndarray:
        """Map manifest ``row_id``s to feature-store row positions."""
        try:
            return np.asarray([self._row_of[int(r)] for r in row_ids], dtype=np.int64)
        except KeyError as exc:
            raise KeyError(f"row_id {exc.args[0]} is not in this feature store") from exc

    def load(
        self,
        layer: str,
        representation: str,
        row_ids: Optional[Iterable[int]] = None,
        dtype: type = np.float32,
    ) -> np.ndarray:
        """Load ``[n, D]`` features, upcast to ``float32`` (plan 14.2).

        Args:
            layer: Report name (``"L01"``, ...).
            representation: One of :attr:`representations`.
            row_ids: Manifest row ids to fetch, in the order given.  ``None``
                returns every stored row in feature-row order.
            dtype: Output dtype; ``float32`` per the plan.
        """
        if layer not in self.layer_names:
            raise KeyError(f"unknown layer {layer!r}; store has {self.layer_names}")
        if representation not in self.representations:
            raise KeyError(f"unknown representation {representation!r}; store has {self.representations}")
        array = self._root[layer][representation]
        if row_ids is None:
            return np.asarray(array[:], dtype=dtype)
        positions = self.feature_rows_for(row_ids)
        order = np.argsort(positions, kind="stable")
        block = np.asarray(array.oindex[positions[order]], dtype=dtype)
        inverse = np.empty_like(order)
        inverse[order] = np.arange(order.size)
        return block[inverse]
