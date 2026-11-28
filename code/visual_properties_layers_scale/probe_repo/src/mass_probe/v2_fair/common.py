"""Shared primitives of protocol v2_fair.

This file only imports and reuses v1 modules (read-only) and does not modify any v1 file:

* Image and mask loading for the mass task = the same operations as v1 ``scripts/36._load_image_and_mask``
  (replicated line by line in :func:`load_mass_image_and_mask`; letterboxing uses v1
  ``data.abo_manifest.letterbox_to_square``, mask resizing uses v1 ``mask_pooling.resize_mask_nearest(mode="nearest-exact")``).
* Mass pooling = v1 ``mask_pooling.patch_occupancy`` + ``pooled_from_patch_weights`` (soft-occupancy weighting,
  identical for all models).
* Material pooling = the logic of v1 ``material_pair.backbones._siglip_object_weights`` (hard 0.5 occupancy; if there
  are 0 hard patches, fall back to patches with occupancy > 0), implemented as the batched
  :func:`material_object_weights` (elementwise equivalent).
* Material valid = number of hard-0.5 patches >= :data:`MATERIAL_MIN_HARD_TOKENS` (=1), i.e. "coverage < 1 token is
  invalid"; invalid samples are recorded faithfully as ``valid=False`` and their vectors are still pooled with the
  fallback rule (no mean / zero filling; the global drop set is decided at readout time).

Geometry (identical for all models and tasks)::

    image (H, W) --letterbox_to_square(white 255 / mask 0, centred)--> (S0, S0), S0 = max(H, W)
                 --RGB: interpolation given by spec.resize to (side, side); mask: nearest-exact to (side, side)-->
    x01 [3, side, side] float32 in [0, 1] (model-specific normalisation is done inside the Extractor)

Store layout (one self-contained directory per key)::

    features/v2_fair/<task>/<model>/<key>/
        features.npz   # representation vectors [N, C] float32 + per-row statistics (see REPS_* and ROW_STATS)
        index.parquet  # row order = manifest order (same for all models), with sample_id, valid, n_hard, occ_sum ...
        meta.json      # protocol_version="v2_fair", geometry, precision, candidate keys, sample_ids ...
        DONE           # merge-complete marker (presence = complete; skipped idempotently)
        _parts/p{i:03d}of{n:03d}.npz(.done)   # shards of --part i/n (deleted after merging)

key = position (noiseless models) or f"{position}_s{sigma:.3f}" (diffusion / flow models; sigma grid given in the spec).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from mass_probe.data.abo_manifest import letterbox_to_square
from mass_probe.features.mask_pooling import patch_occupancy, pooled_from_patch_weights, resize_mask_nearest

PROTOCOL_VERSION = "v2_fair"

REPO: Path = Path(__file__).resolve().parents[3]
ROOT: Path = Path(os.environ.get("MASS_PROBE_ROOT", os.environ.get("DATA_ROOT", "")))
FEATURE_ROOT: Path = REPO / "features" / "v2_fair"
SMOKE_FEATURE_ROOT: Path = REPO / "features" / "v2_fair_smoke"
MS_MODELS: Path = Path(os.environ.get("MODEL_ROOT", str(ROOT / "cache" / "hf"))) / "modelscope" / "models"
HF_HUB: Path = Path(os.environ.get("MODEL_ROOT", str(ROOT / "cache" / "hf"))) / "hub"

TASKS: Tuple[str, ...] = ("mass136", "abo_material", "paco_material")
MATERIAL_TASKS: Tuple[str, ...] = ("abo_material", "paco_material")

TASK_SOURCES: Dict[str, Dict[str, str]] = {
    "mass136": {
        "manifest": "data/manifests/abo_mass136.parquet",
        "data_root": str(ROOT / "data" / "ABO_derived" / "mass136_dataset"),
    },
    "abo_material": {
        "manifest": "data/manifests/material_pair_abo.parquet",
        "data_root": str(ROOT / "data" / "ABO_derived" / "material_pair"),
    },
    "paco_material": {
        "manifest": "data/manifests/material_pair_paco.parquet",
        "data_root": str(ROOT / "data" / "PACO"),
    },
}

MATERIAL_OCCUPANCY_THRESHOLD: float = 0.5
MATERIAL_MIN_HARD_TOKENS: int = 1
REPS_MASS: Tuple[str, ...] = ("target_mask", "cls", "mean")
REPS_MATERIAL: Tuple[str, ...] = ("meanpool", "cls", "mean")
ROW_STATS: Tuple[str, ...] = ("valid", "n_hard", "occ_sum")


def candidate_layers(num_layers: int) -> List[int]:
    """Candidate layers of an image encoder (1-based): {ceil(L/4), ceil(L/2), ceil(3L/4), L}, deduplicated, ascending.

    E.g. L=12 -> [3, 6, 9, 12]; 24 -> [6, 12, 18, 24]; 32 -> [8, 16, 24, 32]; 40 -> [10, 20, 30, 40].
    """
    L = int(num_layers)
    if L < 1:
        raise ValueError(f"num_layers must be >= 1, got {L}")
    return sorted({math.ceil(L / 4), math.ceil(L / 2), math.ceil(3 * L / 4), L})


def layer_key(layer_1based: int) -> str:
    """1-based layer number -> v1 report name ("L06", "L24"), consistent with v1 ``layer_report_name``."""
    return f"L{int(layer_1based):02d}"


def sigma_tag(sigma: Optional[float]) -> str:
    return "" if sigma is None else f"_s{float(sigma):.3f}"


def key_name(position: str, sigma: Optional[float] = None) -> str:
    """Store subdirectory name: noiseless -> position; noisy -> f"{position}_s{sigma:.3f}"."""
    return f"{position}{sigma_tag(sigma)}"


@dataclass(frozen=True)
class ModelSpec:
    """Static description of one model under v2_fair (each models/<family>.py exports ``SPECS: dict[name -> ModelSpec]``).

    Required:
        name: model name (= store directory name, same as the row name in the v1 tables, e.g. ``dinov3_vitl16``).
        family: model family (= module name, e.g. ``dinov3``).
        input_side: letterbox square side for the mass task (mass136).
        positions: candidate positions (image encoders = layer_key of candidate_layers(L); diffusion = the 5 v1 positions).
        noise_grid: sigma grid for the mass task; None = a single noiseless forward.
        precision: precision description (written to meta, e.g. "fp32 weights + bf16 autocast").
        weights_dir: local weights directory / file.
        env: conda environment name.

    Optional (defaults have no effect on noiseless image models):
        material_side: letterbox square side for the material tasks; None -> input_side.
        noise_grid_material: sigma grid for the material tasks; None -> noise_grid.
        noise_k / noise_seeds: number of noise samples and seeds per sigma>0 (00_extract averages the pooled results
            of K extract calls; for sigma=None or sigma=0 only 1 forward with seed=None).
        resize: interpolation from the square letterboxed image to side (a key of :data:`RESIZERS`, or a picklable
            module-level function ``f(square_uint8_hwc: np.ndarray, side: int) -> torch.Tensor[3, side, side] float32 in [0,1]``).
        batch_size / batch_size_material: default batch size (number of images; overridable with CLI --batch-size).
        model_dtype / autocast_dtype: for the record only (the Extractor follows its own implementation).
        extra: arbitrary metadata (parameter count, hf_id, sha256, v1 provenance ...), written to meta as-is.
    """

    name: str
    family: str
    input_side: int
    positions: Tuple[str, ...]
    noise_grid: Optional[Tuple[float, ...]] = None
    precision: str = "fp32 weights + bf16 autocast"
    weights_dir: str = ""
    env: str = "diffusion_encoder"
    material_side: Optional[int] = None
    noise_grid_material: Optional[Tuple[float, ...]] = None
    noise_k: int = 4
    noise_seeds: Tuple[int, ...] = (1000, 1001, 1002, 1003)
    resize: Union[str, Callable[..., torch.Tensor]] = "tv_bilinear_aa"
    batch_size: int = 32
    batch_size_material: Optional[int] = None
    model_dtype: str = "float32"
    autocast_dtype: Optional[str] = "bfloat16"
    extra: Mapping[str, Any] = field(default_factory=dict)

    def side_for(self, task: str) -> int:
        if task == "mass136":
            return int(self.input_side)
        if task in MATERIAL_TASKS or task.endswith("_material"):
            return int(self.material_side or self.input_side)
        return int(self.input_side)

    def sigmas_for(self, task: str) -> List[Optional[float]]:
        """List of sigmas to iterate over for this task; noiseless models return [None]."""
        grid = self.noise_grid
        if task != "mass136" and self.noise_grid_material is not None:
            grid = self.noise_grid_material
        if grid is None:
            return [None]
        return [float(s) for s in grid]

    def k_for(self, sigma: Optional[float]) -> int:
        if sigma is None or float(sigma) == 0.0:
            return 1
        return int(self.noise_k)

    def seeds_for(self, sigma: Optional[float]) -> List[Optional[int]]:
        if sigma is None or float(sigma) == 0.0:
            return [None]
        seeds = list(self.noise_seeds)[: self.noise_k]
        if len(seeds) != self.noise_k:
            raise ValueError(f"{self.name}: noise_seeds {self.noise_seeds} shorter than noise_k={self.noise_k}")
        return seeds

    def keys_for(self, task: str) -> List[str]:
        """List of candidate keys (positions x sigma), written to meta's candidate_keys."""
        return [key_name(p, s) for s in self.sigmas_for(task) for p in self.positions]

    def batch_for(self, task: str) -> int:
        if task != "mass136" and self.batch_size_material:
            return int(self.batch_size_material)
        return int(self.batch_size)

    def resize_name(self) -> str:
        r = self.resize
        return r if isinstance(r, str) else f"{getattr(r, '__module__', '?')}.{getattr(r, '__qualname__', repr(r))}"

    def to_meta(self) -> Dict[str, Any]:
        d = asdict(self)
        d["resize"] = self.resize_name()
        d["extra"] = dict(self.extra)
        return d


class Extractor:
    """The object returned by ``build(spec, device) -> Extractor`` must provide:

    * ``extract(x, sigma=None, seed=None) -> Dict[str, torch.Tensor]``
        - ``x``: ``[B, 3, S, S]`` float32 in [0, 1], already letterboxed and resized to ``spec.side_for(task)``, on
          ``device``; normalisation (ImageNet / 0.5 etc.) is done by the Extractor itself.
        - returns ``{position: token grid [B, gh, gw, C]}``, which must contain all positions of ``spec.positions``
          (from the same forward, captured by hooks); grids may differ per position (S must be divisible by gh and gw);
          any dtype (converted to float32 before pooling).
        - ``sigma``/``seed``: noise level and noise-sample seed for diffusion models (00_extract calls K times for
          sigma>0, with seeds from spec.noise_seeds).
    * optional ``last_globals: Dict[str, torch.Tensor]``: global tokens ``{position: [B, C]}`` (e.g. CLS) of the most
      recent ``extract``, stored as rep ``cls``; models without this attribute (or with it empty) store no ``cls``.
    * optional ``describe() -> dict``: backbone description written to meta.
    """

    def extract(self, x: torch.Tensor, sigma: Optional[float] = None, seed: Optional[int] = None) -> Dict[str, torch.Tensor]:
        raise NotImplementedError


def _resize_tv_bilinear_aa(square: np.ndarray, side: int) -> torch.Tensor:
    """Same operations as v1 ``build_rgb_transform((side, side))`` (bilinear+antialias on uint8, then /255).

    I.e. the RGB path of DINOv3 / MAE / VGGT (v1 scripts/36, 44_extra, 66), without normalisation.
    """
    from mass_probe.features.transforms import build_rgb_transform

    tf = _TV_CACHE.get(("bilinear", side))
    if tf is None:
        tf = build_rgb_transform((side, side), mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0), antialias=True)
        _TV_CACHE[("bilinear", side)] = tf
    return tf(square)


def _resize_tv_bicubic_aa(square: np.ndarray, side: int) -> torch.Tensor:
    """v1 SigLIP ``_siglip_transform``: bicubic+antialias on uint8, then /255 (without normalisation)."""
    from torchvision.transforms import v2

    tf = _TV_CACHE.get(("bicubic", side))
    if tf is None:
        tf = v2.Compose(
            [
                v2.ToImage(),
                v2.Resize((side, side), interpolation=v2.InterpolationMode.BICUBIC, antialias=True),
                v2.ToDtype(torch.float32, scale=True),
            ]
        )
        _TV_CACHE[("bicubic", side)] = tf
    return tf(square)


def _resize_pil_bicubic(square: np.ndarray, side: int) -> torch.Tensor:
    """v1 DINOv2 / MoGe2 / Qwen (scripts/53, 44_qwen): PIL BICUBIC to side, then /255."""
    from PIL import Image

    pil = Image.fromarray(square).resize((side, side), Image.BICUBIC)
    return torch.from_numpy(np.asarray(pil, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()


def _resize_pil_bilinear(square: np.ndarray, side: int) -> torch.Tensor:
    """PIL BILINEAR to side, then /255 (the common default resample=2 of HF image processors)."""
    from PIL import Image

    pil = Image.fromarray(square).resize((side, side), Image.BILINEAR)
    return torch.from_numpy(np.asarray(pil, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()


_TV_CACHE: Dict[Tuple[str, int], Any] = {}

RESIZERS: Dict[str, Callable[[np.ndarray, int], torch.Tensor]] = {
    "tv_bilinear_aa": _resize_tv_bilinear_aa,
    "tv_bicubic_aa": _resize_tv_bicubic_aa,
    "pil_bicubic": _resize_pil_bicubic,
    "pil_bilinear": _resize_pil_bilinear,
}


def get_resizer(resize: Union[str, Callable[..., torch.Tensor]]) -> Callable[[np.ndarray, int], torch.Tensor]:
    if callable(resize):
        return resize
    if resize not in RESIZERS:
        raise KeyError(f"unknown resize mode {resize!r}; known: {sorted(RESIZERS)}")
    return RESIZERS[resize]


def read_rgb_uint8(path: Union[str, Path]) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def read_mask_binary(path: Union[str, Path], expect_hw: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """mask PNG -> float32 {0,1} (> 127 is foreground, as in v1); raises ValueError if its size differs from the image (v1 also records a load error)."""
    from PIL import Image

    mask = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    if expect_hw is not None and tuple(mask.shape[:2]) != tuple(expect_hw):
        raise ValueError(f"{path}: mask {mask.shape} != image {tuple(expect_hw)}")
    return (mask > 127).astype(np.float32)


def letterbox_rgb(rgb: np.ndarray, side: int, resize: Union[str, Callable[..., torch.Tensor]] = "tv_bilinear_aa", fill: int = 255) -> torch.Tensor:
    """image uint8 [H, W, 3] -> centred square on white -> resize to side -> float32 [3, side, side] in [0, 1]."""
    sq = letterbox_to_square(rgb, fill=fill)
    return get_resizer(resize)(sq, int(side))


def letterbox_mask(mask01: np.ndarray, side: int) -> torch.Tensor:
    """mask float32 {0,1} [H, W] -> centred zero-padded square -> nearest-exact to side -> float32 [1, side, side]."""
    sq = letterbox_to_square(np.asarray(mask01, dtype=np.float32), fill=0.0)
    return resize_mask_nearest(torch.from_numpy(sq)[None, None], (int(side), int(side)), mode="nearest-exact")[0]


def letterbox(
    img: np.ndarray,
    mask: Optional[np.ndarray],
    side: int,
    fill: int = 255,
    resize: Union[str, Callable[..., torch.Tensor]] = "tv_bilinear_aa",
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """``letterbox(img, mask, side, fill=white) -> tensors``: returns (x01 [3,S,S], mask [1,S,S] or None).

    ``mask`` may be a raw uint8 mask (> 127 foreground) or an already binarised float {0,1}.
    """
    if mask is not None and tuple(mask.shape[:2]) != tuple(img.shape[:2]):
        raise ValueError(f"mask {mask.shape} != image {img.shape[:2]}")
    x = letterbox_rgb(img, side, resize=resize, fill=fill)
    m = None
    if mask is not None:
        m01 = (mask > 127).astype(np.float32) if mask.dtype == np.uint8 else (np.asarray(mask) > 0.5).astype(np.float32)
        m = letterbox_mask(m01, side)
    return x, m


def load_mass_image_and_mask(
    rgb_path: Union[str, Path], mask_path: Union[str, Path], side: int, resize: Union[str, Callable[..., torch.Tensor]] = "tv_bilinear_aa"
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Line-by-line replica of v1 ``scripts/36._load_image_and_mask`` (without normalisation): returns (x01 [3,S,S], mask [1,S,S]).

    v1 original: rgb uint8 -> letterbox_to_square(fill=255); mask (>127).float32 -> letterbox_to_square(fill=0);
    rgb_transform(rgb_sq) (= the resize part of build_rgb_transform((S,S), mean, std));
    resize_mask_nearest(mask_sq[None,None], (S,S), "nearest-exact")[0].
    """
    rgb = read_rgb_uint8(rgb_path)
    from PIL import Image

    mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
    if mask.shape != rgb.shape[:2]:
        raise ValueError(f"{mask_path}: mask {mask.shape} != image {rgb.shape[:2]}")
    rgb_sq = letterbox_to_square(rgb, fill=255)
    mask_sq = letterbox_to_square((mask > 127).astype(np.float32), fill=0.0)
    x01 = get_resizer(resize)(rgb_sq, int(side))
    mask_t = resize_mask_nearest(torch.from_numpy(mask_sq)[None, None], (int(side), int(side)), mode="nearest-exact")[0]
    return x01, mask_t


def grid_to_tokens(grid: torch.Tensor) -> torch.Tensor:
    """[B, gh, gw, C] -> [B, gh*gw, C] (row-major, consistent with the v1 patch order)."""
    if grid.dim() != 4:
        raise ValueError(f"token grid must be [B, gh, gw, C], got {tuple(grid.shape)}")
    b, gh, gw, c = grid.shape
    return grid.reshape(b, gh * gw, c)


def mass_soft_pool(grid: torch.Tensor, masks: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Mass: v1 soft-occupancy weighting (patch_occupancy + pooled_from_patch_weights), identical for all models.

    Args:
        grid: [B, gh, gw, C] token grid (any dtype; converted to float32).
        masks: [B, 1, S, S] {0,1} mask (same geometry as x).
    Returns:
        {"target_mask": [B,C], "mean": [B,C], "occ_sum": [B], "n_hard": [B]} (float32 / int32).
    """
    tokens = grid_to_tokens(grid).to(torch.float32)
    gh, gw = int(grid.shape[1]), int(grid.shape[2])
    w = patch_occupancy(masks.to(tokens.device, torch.float32), (gh, gw)).flatten(1)
    pooled, eff = pooled_from_patch_weights(tokens, w)
    return {
        "target_mask": pooled,
        "mean": tokens.mean(dim=1),
        "occ_sum": eff,
        "n_hard": (w >= MATERIAL_OCCUPANCY_THRESHOLD).sum(dim=1).to(torch.int32),
    }


def material_object_weights(masks: torch.Tensor, grid_hw: Tuple[int, int], threshold: float = MATERIAL_OCCUPANCY_THRESHOLD) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched version of v1 ``_siglip_object_weights`` (elementwise equivalent).

    Args:
        masks: [M, 1, S, S] {0,1}.
        grid_hw: (gh, gw).
    Returns:
        (w [M, N] float32 in {0,1}, n_hard [M] int32, occ_sum [M] float32);
        w = (occ >= threshold); if a row has n_hard == 0, that row uses w = (occ > 0) (fallback, as in v1).
    """
    occ = patch_occupancy(masks.to(torch.float32), grid_hw).flatten(1)
    hard = (occ >= threshold).to(torch.float32)
    n_hard = hard.sum(dim=1)
    any_ = (occ > 0).to(torch.float32)
    w = torch.where((n_hard == 0).unsqueeze(1), any_, hard)
    return w, n_hard.to(torch.int32), occ.sum(dim=1)


def material_pool_image(tokens: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Tokens [N, C] of one image and the weights [m, N] of its m instances -> [m, C] (= the math of v1 pooled_from_patch_weights)."""
    tokens = tokens.to(torch.float32)
    w = w.to(tokens.device, torch.float32)
    eff = w.sum(dim=1).clamp_min(1e-6).unsqueeze(1)
    return (w @ tokens) / eff


def material_valid(n_hard: Union[np.ndarray, torch.Tensor], min_tokens: int = MATERIAL_MIN_HARD_TOKENS):
    """Material valid: number of hard-0.5 patches >= min_tokens (default 1)."""
    return n_hard >= min_tokens


@dataclass
class TaskTable:
    """Sample table of one task (row order = manifest order, same for all models).

    Attributes:
        task: task name.
        df: pandas DataFrame (with ``sample_id``, ``rgb_abspath``, ``mask_abspath``, ``image_key``).
        groups: lists of row indices grouped by image (first-seen order); one group per row for the mass task.
    """

    task: str
    df: Any
    groups: List[List[int]]

    @property
    def sample_ids(self) -> List[str]:
        return [str(s) for s in self.df["sample_id"].tolist()]

    def part_groups(self, part: int, n_parts: int, batch: int = 1) -> List[List[int]]:
        """--part i/n: split contiguously by image group and return the groups of this shard.

        Shard boundaries are aligned to multiples of ``batch`` (first cut into batches, then the batches are divided
        evenly among shards), so for the same batch size the composition of every forward batch is independent of the
        number of shards (under bf16 autocast forward results depend on the batch composition).
        """
        if not (0 <= part < n_parts):
            raise ValueError(f"part {part} not in [0, {n_parts})")
        ng = len(self.groups)
        b = max(1, int(batch))
        nb = (ng + b - 1) // b
        lo = ((nb * part) // n_parts) * b
        hi = min(ng, ((nb * (part + 1)) // n_parts) * b)
        return self.groups[lo:hi]


def load_task_table(task: str, limit: int = 0) -> TaskTable:
    """Read the manifest and build the sample table.

    * mass136: valid rows of abo_mass136.parquet, stably sorted by row_id (= v1 scripts/36); sample_id from the manifest column.
    * abo_material: original order of material_pair_abo.parquet; sample_id = image_id; rgb/mask = <root>/<image_id>/{orig.jpg,mask.png}
      (= v1 resolve_instance_paths("abo")).
    * paco_material: original order of material_pair_paco.parquet; sample_id = f"{image_id}_{ann_id}"; rgb/mask = the
      manifest's image_path/mask_path (mapped to local paths by v1 remap_legacy_path, = v1 manifest_columns_resolver).
    ``limit > 0``: mass takes the first limit rows; material takes the first limit instances (truncated by whole image:
    all images containing the first limit rows are kept, then truncated to limit rows).
    """
    import pandas as pd

    from mass_probe.paths import remap_legacy_path

    src = TASK_SOURCES[task]
    man = pd.read_parquet(REPO / src["manifest"])
    root = Path(src["data_root"])
    if task == "mass136":
        df = man[man["valid"]].sort_values("row_id", kind="stable").reset_index(drop=True)
        df["rgb_abspath"] = [str(root / str(p)) for p in df["rgb_path"]]
        df["mask_abspath"] = [str(root / str(p)) for p in df["mask_path"]]
        df["image_key"] = df["sample_id"].astype(str)
    elif task == "abo_material":
        df = man.reset_index(drop=True).copy()
        df["sample_id"] = df["image_id"].astype(str)
        df["rgb_abspath"] = [str(root / str(i) / "orig.jpg") for i in df["image_id"]]
        df["mask_abspath"] = [str(root / str(i) / "mask.png") for i in df["image_id"]]
        df["image_key"] = df["image_id"].astype(str)
    elif task == "paco_material":
        df = man.reset_index(drop=True).copy()
        df["sample_id"] = [f"{int(i)}_{int(a)}" for i, a in zip(df["image_id"], df["ann_id"])]
        df["rgb_abspath"] = [remap_legacy_path(str(p)) for p in df["image_path"]]
        df["mask_abspath"] = [remap_legacy_path(str(p)) for p in df["mask_path"]]
        df["image_key"] = df["image_id"].astype(str)
    else:
        raise ValueError(f"unknown task {task!r}; known {TASKS}")
    if not df["sample_id"].is_unique:
        raise RuntimeError(f"{task}: sample_id not unique")
    if limit and limit > 0:
        df = df.iloc[: int(limit)].reset_index(drop=True)
    groups: Dict[str, List[int]] = {}
    for i, k in enumerate(df["image_key"].tolist()):
        groups.setdefault(k, []).append(i)
    return TaskTable(task=task, df=df, groups=list(groups.values()))


class GroupDataset(torch.utils.data.Dataset):
    """One item = one image and all its instance masks (one mask per image for the mass task)."""

    def __init__(self, table: TaskTable, groups: List[List[int]], side: int, resize: Union[str, Callable[..., torch.Tensor]]):
        self.groups = groups
        self.side = int(side)
        self.resize = resize
        self.rgb = table.df["rgb_abspath"].tolist()
        self.mask = table.df["mask_abspath"].tolist()
        self.task = table.task

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, gi: int) -> Dict[str, Any]:
        rows = self.groups[gi]
        out: Dict[str, Any] = {"rows": rows, "x": None, "masks": None, "ok": [], "errors": []}
        try:
            if self.task == "mass136":
                r = rows[0]
                x, m = load_mass_image_and_mask(self.rgb[r], self.mask[r], self.side, self.resize)
                out.update(x=x, masks=m[None], ok=[True])
                return out
            rgb = read_rgb_uint8(self.rgb[rows[0]])
            x = letterbox_rgb(rgb, self.side, resize=self.resize)
        except Exception as exc:
            out["errors"] = [{"row": int(r), "stage": "rgb_load", "error": repr(exc)} for r in rows]
            out["ok"] = [False] * len(rows)
            return out
        masks = []
        for r in rows:
            try:
                m01 = read_mask_binary(self.mask[r], expect_hw=rgb.shape[:2])
                masks.append(letterbox_mask(m01, self.side))
                out["ok"].append(True)
            except Exception as exc:
                masks.append(torch.zeros(1, self.side, self.side, dtype=torch.float32))
                out["ok"].append(False)
                out["errors"].append({"row": int(r), "stage": "mask_load", "error": repr(exc)})
        out.update(x=x, masks=torch.stack(masks))
        return out


def collate_groups(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return items


def store_dir(out_root: Union[str, Path], task: str, model: str, key: str) -> Path:
    return Path(out_root) / task / model / key


def part_name(part: int, n_parts: int) -> str:
    return f"p{int(part):03d}of{int(n_parts):03d}"


def part_path(out_root: Union[str, Path], task: str, model: str, key: str, part: int, n_parts: int) -> Path:
    return store_dir(out_root, task, model, key) / "_parts" / f"{part_name(part, n_parts)}.npz"


def is_done(path: Path) -> bool:
    return Path(str(path) + ".done").exists() if path.suffix == ".npz" else (path / "DONE").exists()


def key_done(out_root: Union[str, Path], task: str, model: str, key: str) -> bool:
    return (store_dir(out_root, task, model, key) / "DONE").exists()


def atomic_savez(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_part(path: Path, arrays: Mapping[str, np.ndarray], info: Mapping[str, Any]) -> None:
    """Write one (key, part) shard and mark it done (npz is written to a temp file and renamed; .done is written last)."""
    atomic_savez(path, arrays)
    atomic_write_text(Path(str(path) + ".done"), json.dumps(dict(info), sort_keys=True, default=str))


def sha256_strings(items: Iterable[str]) -> str:
    h = hashlib.sha256()
    for s in items:
        h.update(str(s).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def file_sha256(path: Union[str, Path], chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class _Lock:
    """O_EXCL file lock (prevents concurrent merging); stale locks (> 2 h) are cleaned up automatically."""

    def __init__(self, path: Path):
        self.path = path
        self.fd: Optional[int] = None

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(self.fd, f"{os.getpid()} {time.time()}".encode())
            return True
        except FileExistsError:
            try:
                if time.time() - self.path.stat().st_mtime > 7200:
                    self.path.unlink()
                    return self.acquire()
            except FileNotFoundError:
                return self.acquire()
            return False

    def release(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass


def merge_parts(
    out_root: Union[str, Path],
    task: str,
    model: str,
    key: str,
    n_parts: int,
    table: TaskTable,
    meta: Mapping[str, Any],
    keep_parts: bool = False,
) -> Optional[Dict[str, Any]]:
    """If all n shards of the key are done, merge them in shard order into features.npz + index.parquet + meta.json + DONE.

    Returns the written meta; returns None if shards are missing or another process is merging. Merging checks that
    the row indices cover all samples in the same order as the table.
    """
    d = store_dir(out_root, task, model, key)
    if (d / "DONE").exists():
        return None
    parts = [part_path(out_root, task, model, key, i, n_parts) for i in range(n_parts)]
    if not all(Path(str(p) + ".done").exists() for p in parts):
        return None
    others = [p for p in (d / "_parts").glob("p*of*.npz") if p not in parts and not p.name.endswith(f"of{n_parts:03d}.npz")]
    if others:
        raise RuntimeError(f"{d}: found shards with a different n_parts: {[o.name for o in others][:4]}")
    lock = _Lock(d / ".merge.lock")
    if not lock.acquire():
        return None
    try:
        if (d / "DONE").exists():
            return None
        loaded = [dict(np.load(p, allow_pickle=False)) for p in parts]
        rows = np.concatenate([x["rows"] for x in loaded])
        n = len(table.df)
        if rows.shape[0] != n or not np.array_equal(rows, np.arange(n)):
            raise RuntimeError(f"{d}: merged rows do not cover 0..{n - 1} in order (got {rows.shape[0]} rows)")
        names = sorted({k for x in loaded for k in x.keys() if k != "rows"})
        arrays = {}
        for k in names:
            ref = next(x[k] for x in loaded if k in x)
            blocks = []
            for x in loaded:
                if k in x:
                    blocks.append(x[k])
                elif len(x["rows"]) == 0:
                    blocks.append(np.zeros((0,) + ref.shape[1:], dtype=ref.dtype))
                else:
                    raise RuntimeError(f"{d}: shard with {len(x['rows'])} rows lacks array {k!r}")
            arrays[k] = np.concatenate(blocks)
        arrays["sample_id"] = np.asarray(table.sample_ids)
        n_nan = int(sum(int(np.isnan(v).sum()) for v in arrays.values() if np.issubdtype(v.dtype, np.floating)))
        n_inf = int(sum(int(np.isinf(v).sum()) for v in arrays.values() if np.issubdtype(v.dtype, np.floating)))
        atomic_savez(d / "features.npz", arrays)

        idx = _index_frame(table)
        for s in ROW_STATS:
            if s in arrays:
                idx[s] = arrays[s]
        idx.to_parquet(d / "index.parquet", index=False)

        reps = {k: list(arrays[k].shape[1:]) for k in names if arrays[k].ndim == 2}
        full_meta = dict(meta)
        full_meta.update(
            {
                "protocol_version": PROTOCOL_VERSION,
                "task": task,
                "model": model,
                "key": key,
                "n_rows": int(n),
                "n_valid": int(arrays["valid"].sum()) if "valid" in arrays else None,
                "n_nan": n_nan,
                "n_inf": n_inf,
                "reps": reps,
                "npz_keys": sorted(arrays.keys()),
                "n_parts": int(n_parts),
                "sample_ids_sha256": sha256_strings(table.sample_ids),
                "sample_ids": table.sample_ids,
                "merged_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
        )
        part_infos = []
        for p in parts:
            try:
                part_infos.append(json.loads(Path(str(p) + ".done").read_text()))
            except Exception:
                part_infos.append({})
        full_meta["parts"] = part_infos
        errs = [e for pi in part_infos for e in pi.get("load_errors", [])]
        full_meta["n_load_errors"] = len(errs)
        full_meta["load_errors"] = errs
        atomic_write_text(d / "meta.json", json.dumps(full_meta, indent=1, sort_keys=True, default=str))
        atomic_write_text(d / "DONE", time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
        if not keep_parts:
            for p in parts:
                for q in (p, Path(str(p) + ".done")):
                    try:
                        q.unlink()
                    except FileNotFoundError:
                        pass
            try:
                (d / "_parts").rmdir()
            except OSError:
                pass
        return full_meta
    finally:
        lock.release()


_INDEX_COLS: Dict[str, Tuple[str, ...]] = {
    "mass136": (
        "row_id", "sample_id", "image_id", "group_key", "split", "product_type", "num_instances",
        "target_log2_mass", "effective_patch_area",
    ),
    "abo_material": (
        "sample_id", "image_id", "item_id", "product_type", "material", "material_raw", "mask_source",
        "split_s1", "fold_s2",
    ),
    "paco_material": (
        "sample_id", "image_id", "ann_id", "is_part", "obj_ann_id", "parent_ann_id", "lvis_category", "category_id",
        "material", "material_raw", "paco_split", "split_s1", "fold_s2",
    ),
}


def _index_frame(table: TaskTable):
    import pandas as pd

    cols = [c for c in _INDEX_COLS.get(table.task, ("sample_id",)) if c in table.df.columns]
    idx = table.df[cols].copy().reset_index(drop=True)
    idx.insert(0, "feature_row", np.arange(len(idx), dtype=np.int64))
    return idx


def load_store(out_root: Union[str, Path], task: str, model: str, key: str) -> Tuple[Dict[str, np.ndarray], Any, Dict[str, Any]]:
    """Read a completed key store: (arrays, index DataFrame, meta). Used by readout / smoke tests / regression checks."""
    import pandas as pd

    d = store_dir(out_root, task, model, key)
    if not (d / "DONE").exists():
        raise FileNotFoundError(f"store not done: {d}")
    arrays = dict(np.load(d / "features.npz", allow_pickle=False))
    idx = pd.read_parquet(d / "index.parquet")
    meta = json.loads((d / "meta.json").read_text())
    return arrays, idx, meta


def geometry_meta(spec: ModelSpec, task: str) -> Dict[str, Any]:
    side = spec.side_for(task)
    return {
        "input_side": side,
        "letterbox": "centred square (S0=max(H,W)); RGB fill 255 (white), mask fill 0; whole image, aspect preserved",
        "rgb_resize": spec.resize_name(),
        "mask_resize": "nearest-exact (v1 resize_mask_nearest) after letterbox; mask = (png > 127)",
        "mass_loader": "v1 scripts/36._load_image_and_mask ops (common.load_mass_image_and_mask)" if task == "mass136" else None,
        "pooling": (
            "soft occupancy: patch_occupancy (area average) + pooled_from_patch_weights (v1 mask_pooling)"
            if task == "mass136"
            else "hard occupancy >= 0.5, fallback occupancy > 0 when no hard patch (v1 _siglip_object_weights), mean of tokens"
        ),
        "valid_rule": (
            "mass136: manifest valid (all rows); n_hard/occ_sum recorded"
            if task == "mass136"
            else f"n_hard(occ>=0.5) >= {MATERIAL_MIN_HARD_TOKENS}; invalid rows keep their fallback-pooled vector (no fill)"
        ),
    }
