"""Dataset-agnostic feature extraction for the material-pair probe (plan M3, sec 1.1/1.2).

One row of an *instance table* is one object: an RGB image plus a binary
foreground ``mask.png`` of the same size.  This module turns each such
``(image, mask)`` pair into the pooled DINOv3 representations and colour
baselines the plan pins, and is deliberately free of any ABO- or PACO-specific
knowledge: the caller supplies, per instance, an ``rgb_path`` and a ``mask_path``
(see :func:`resolve_instance_paths` for the two shipped datasets), so the same
code path serves M3a (ABO) and M3b (PACO).

Protocol (plan section 1.1)
---------------------------
* **Preprocessing** -- resize the whole image so the *short* side is 512, the
  *long* side is capped at 1024, and both sides are rounded to a multiple of 16
  (:func:`compute_target_size`).  RGB uses the official DINOv3 transform
  (ImageNet mean/std, antialiased bilinear); the mask is resized with
  nearest-neighbour to the identical geometry.
* **One forward** over the frozen backbone yields, per requested block, the
  ``norm`` tokens (through the final LayerNorm -- exactly what the shared
  :class:`~mass_probe.features.dinov3_adapter.Dinov3FeatureExtractor` returns)
  **and** the ``raw`` tokens (the block output *before* the final norm).  Both
  come from the *same* ``output_hidden_states`` forward; ``raw`` is
  ``hidden_states[i + 1]`` and ``norm`` is ``final_norm(hidden_states[i + 1])``,
  so the norm stream is bit-identical to ``extractor.extract``.
* **Object patches** -- the mask is area-averaged down to the patch grid
  (:func:`~mass_probe.features.mask_pooling.patch_occupancy`); a patch counts as
  an *object patch* when its occupancy is ``>= 0.5`` (a **hard** threshold, i.e.
  a uniform mean over object patches -- this is *not* the soft occupancy
  weighting used by the mass probe).  An instance with fewer than four object
  patches is flagged ``valid = False`` rather than being silently dropped.

Per-instance representations stored (plan M3 deliverables)
---------------------------------------------------------
============================  =========================================================
``meanpool_{norm,raw}_<L>``   uniform mean over object patches (the primary ``f``)
``bboxpool_{norm,raw}_<L>``   uniform mean over every patch inside the object's
                              patch-grid bounding box (context / leakage control)
``cls_{norm,raw}_<L>``        the whole-image CLS token
``maxpool_{norm,raw}_<L>``    element-wise max over object patches (last + middle
                              layer only, mean-vs-max ablation)
``hsv_hist``                  8x8x8 HSV histogram over mask-interior pixels (sum 1)
``rgb_mean`` / ``rgb_std``    per-channel RGB mean / std over mask-interior pixels
``mask_area_ratio``           object pixels / total pixels at extraction resolution
``n_patches`` / ``valid``     object-patch count and the ``>= 4`` validity flag
============================  =========================================================

Every pooled vector is ``float32`` (plan: ``float16`` allowed only for
non-pooled arrays; here everything stored is pooled or a small baseline, so all
of it is ``float32``).  Nothing is ever ``NaN``: an all-zero mask yields a zero
vector and ``valid = False``, never a division by zero.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from mass_probe.features.dinov3_adapter import Dinov3FeatureExtractor, layer_report_name
from mass_probe.features.mask_pooling import patch_occupancy, pooled_from_patch_weights, resize_mask_nearest
from mass_probe.features.transforms import IMAGENET_MEAN, IMAGENET_STD, build_rgb_transform

__all__ = [
    "MODEL_SPECS",
    "MaterialPairExtractionConfig",
    "ModelSpec",
    "color_baseline_features",
    "compute_target_size",
    "extract_dataset",
    "hsv_histogram",
    "object_and_bbox_weights",
    "resolve_instance_paths",
    "rgb_to_hsv_numpy",
]

PathLike = Union[str, Path]

OCCUPANCY_THRESHOLD: float = 0.5
MIN_OBJECT_PATCHES: int = 4


@dataclass(frozen=True)
class ModelSpec:
    """A backbone's weights, its report-named layers and its ablation layers.

    Attributes:
        name: Output-folder name (``vitl16`` / ``vitb16``).
        weights_dir: Local HuggingFace snapshot directory.
        layer_indices: 0-based block indices to extract (``L04`` == index 3).
        maxpool_layers: Report names of the two layers (middle + last) that also
            get a max-pool, for the mean-vs-max ablation.
    """

    name: str
    weights_dir: str
    layer_indices: Tuple[int, ...]
    maxpool_layers: Tuple[str, ...]

    @property
    def layer_names(self) -> Tuple[str, ...]:
        """Report names (``L04`` ...) of :attr:`layer_indices`."""
        return tuple(layer_report_name(int(i)) for i in self.layer_indices)


_WEIGHTS_ROOT = "/legacy_project_root/cache/hf/modelscope/models"

MODEL_SPECS: Dict[str, ModelSpec] = {
    "vitl16": ModelSpec(
        name="vitl16",
        weights_dir=f"{_WEIGHTS_ROOT}/facebook--dinov3-vitl16-pretrain-lvd1689m/snapshots/master",
        layer_indices=(3, 7, 11, 15, 19, 23),
        maxpool_layers=("L12", "L24"),
    ),
    "vitb16": ModelSpec(
        name="vitb16",
        weights_dir=f"{_WEIGHTS_ROOT}/facebook--dinov3-vitb16-pretrain-lvd1689m/snapshots/master",
        layer_indices=(2, 5, 8, 11),
        maxpool_layers=("L06", "L12"),
    ),
}


@dataclass
class MaterialPairExtractionConfig:
    """Settings for one extraction run (plan 1.1)."""

    short_side: int = 512
    long_side_max: int = 1024
    size_multiple: int = 16
    occupancy_threshold: float = OCCUPANCY_THRESHOLD
    min_object_patches: int = MIN_OBJECT_PATCHES
    autocast_dtype: Optional[str] = "bfloat16"
    device: str = "cuda:0"
    hsv_bins: Tuple[int, int, int] = (8, 8, 8)
    progress_every: int = 200

    _DTYPES: Dict[str, torch.dtype] = field(
        default_factory=lambda: {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32},
        repr=False,
    )

    def torch_autocast_dtype(self) -> Optional[torch.dtype]:
        """Resolve :attr:`autocast_dtype` to a torch dtype (``None`` disables it)."""
        if self.autocast_dtype is None:
            return None
        return self._DTYPES[self.autocast_dtype]


def compute_target_size(
    height: int,
    width: int,
    short_side: int = 512,
    long_side_max: int = 1024,
    multiple: int = 16,
) -> Tuple[int, int]:
    """Resize target ``(H, W)``: short side ``short_side``, long side capped, mult of 16.

    The short side is scaled to ``short_side``; if that would push the long side
    past ``long_side_max`` the whole image is scaled down so the long side lands
    exactly on the cap (the short side then falls below ``short_side``).  Both
    sides are finally rounded to the nearest positive multiple of ``multiple`` so
    the patch grid is exact.

    Args:
        height: Original image height.
        width: Original image width.
        short_side: Target length of the shorter side.
        long_side_max: Hard cap on the longer side.
        multiple: Patch size; both output sides are a multiple of it.

    Returns:
        ``(H_out, W_out)``, each a positive multiple of ``multiple``.

    Raises:
        ValueError: If ``height`` or ``width`` is not positive.
    """
    if height <= 0 or width <= 0:
        raise ValueError(f"image size must be positive, got {(height, width)}")
    short = float(min(height, width))
    long = float(max(height, width))
    scale = short_side / short
    if long * scale > long_side_max:
        scale = long_side_max / long
    out_h = _round_to_multiple(height * scale, multiple)
    out_w = _round_to_multiple(width * scale, multiple)
    return out_h, out_w


def _round_to_multiple(value: float, multiple: int) -> int:
    """Round ``value`` to the nearest positive multiple of ``multiple`` (min one)."""
    rounded = int(round(value / multiple)) * multiple
    return max(multiple, rounded)


def object_and_bbox_weights(
    occupancy: torch.Tensor,
    grid_hw: Tuple[int, int],
    threshold: float = OCCUPANCY_THRESHOLD,
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    """Binary object-patch and bounding-box-patch weights from a patch occupancy map.

    A patch is an *object patch* when ``occupancy >= threshold``.  The
    bounding-box weight covers the axis-aligned patch-grid rectangle that
    encloses all object patches (so ``bbox >= object`` always, and pooling over
    it deliberately includes the background corners the tight mask excludes).

    Args:
        occupancy: ``[N]`` (row-major over the grid) or ``[gh, gw]`` occupancy in
            ``[0, 1]``.
        grid_hw: The patch grid ``(gh, gw)``; ``gh * gw`` must equal ``N``.
        threshold: Object-patch occupancy threshold (plan: 0.5).

    Returns:
        ``(object_weights[N], bbox_weights[N], n_object_patches, n_bbox_patches)``
        with both weight vectors ``float32`` in ``{0, 1}``.  When there is no
        object patch, both weight vectors are all-zero and both counts are 0.
    """
    gh, gw = int(grid_hw[0]), int(grid_hw[1])
    occ2d = occupancy.reshape(gh, gw).to(torch.float32)
    obj2d = (occ2d >= threshold).to(torch.float32)
    n_obj = int(obj2d.sum().item())

    bbox2d = torch.zeros_like(obj2d)
    if n_obj > 0:
        rows = torch.nonzero(obj2d.any(dim=1), as_tuple=False).flatten()
        cols = torch.nonzero(obj2d.any(dim=0), as_tuple=False).flatten()
        r0, r1 = int(rows[0].item()), int(rows[-1].item())
        c0, c1 = int(cols[0].item()), int(cols[-1].item())
        bbox2d[r0 : r1 + 1, c0 : c1 + 1] = 1.0
    n_bbox = int(bbox2d.sum().item())
    return obj2d.flatten(), bbox2d.flatten(), n_obj, n_bbox


def masked_max_pool(patch_tokens: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Element-wise max over the patches selected by a binary ``weights`` vector.

    Args:
        patch_tokens: ``[N, D]`` patch tokens (single image, prefix removed).
        weights: ``[N]`` non-negative selection weights; ``> 0`` selects a patch.

    Returns:
        ``[D]`` float32 element-wise maximum over the selected patches, or the
        zero vector when nothing is selected (so the output is never ``NaN``).
    """
    selected = weights > 0
    if not bool(selected.any()):
        return torch.zeros(patch_tokens.shape[-1], dtype=torch.float32, device=patch_tokens.device)
    return patch_tokens[selected].to(torch.float32).amax(dim=0)


def rgb_to_hsv_numpy(rgb: np.ndarray) -> np.ndarray:
    """Vectorised RGB -> HSV, all channels in ``[0, 1]`` (H is hue / 360).

    Args:
        rgb: ``[..., 3]`` float array with values in ``[0, 1]``.

    Returns:
        ``[..., 3]`` float array ``(H, S, V)`` in ``[0, 1]``.
    """
    rgb = np.asarray(rgb, dtype=np.float64)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    maxc = np.max(rgb, axis=-1)
    minc = np.min(rgb, axis=-1)
    delta = maxc - minc

    value = maxc
    saturation = np.where(maxc > 0, delta / np.maximum(maxc, 1e-12), 0.0)

    safe_delta = np.maximum(delta, 1e-12)
    rc = (maxc - r) / safe_delta
    gc = (maxc - g) / safe_delta
    bc = (maxc - b) / safe_delta
    hue = np.zeros_like(maxc)
    hue = np.where(maxc == r, bc - gc, hue)
    hue = np.where(maxc == g, 2.0 + rc - bc, hue)
    hue = np.where(maxc == b, 4.0 + gc - rc, hue)
    hue = (hue / 6.0) % 1.0
    hue = np.where(delta <= 0, 0.0, hue)

    return np.stack([hue, saturation, value], axis=-1).astype(np.float64)


def hsv_histogram(rgb01: np.ndarray, mask_bool: np.ndarray, bins: Sequence[int] = (8, 8, 8)) -> np.ndarray:
    """8x8x8 HSV histogram over the mask-interior pixels, normalised to sum 1.

    Args:
        rgb01: ``[H, W, 3]`` RGB image in ``[0, 1]``.
        mask_bool: ``[H, W]`` boolean object mask.
        bins: Per-channel bin counts; ``(8, 8, 8)`` per the plan -> a 512-vector.

    Returns:
        The flattened, row-major ``float32`` histogram (length ``prod(bins)``).
        An empty mask yields all zeros (never ``NaN``).
    """
    bins_t = tuple(int(b) for b in bins)
    total = int(np.prod(bins_t))
    interior = np.asarray(mask_bool, dtype=bool)
    if not interior.any():
        return np.zeros(total, dtype=np.float32)
    hsv = rgb_to_hsv_numpy(rgb01[interior])
    hist, _ = np.histogramdd(hsv, bins=bins_t, range=[(0.0, 1.0)] * 3)
    hist = hist.astype(np.float64)
    denom = hist.sum()
    if denom > 0:
        hist = hist / denom
    return hist.reshape(-1).astype(np.float32)


def color_baseline_features(
    rgb01: np.ndarray, mask_bool: np.ndarray, bins: Sequence[int] = (8, 8, 8)
) -> Dict[str, np.ndarray]:
    """All plan-1.2 colour baselines for one instance.

    Args:
        rgb01: ``[H, W, 3]`` RGB image in ``[0, 1]`` at extraction resolution.
        mask_bool: ``[H, W]`` boolean object mask, same geometry as ``rgb01``.
        bins: HSV histogram bin counts.

    Returns:
        ``{"hsv_hist": [512], "rgb_mean": [3], "rgb_std": [3],
        "mask_area_ratio": scalar}``, all ``float32`` and free of ``NaN``.
    """
    interior = np.asarray(mask_bool, dtype=bool)
    area_ratio = float(interior.mean()) if interior.size else 0.0
    if interior.any():
        pixels = np.asarray(rgb01, dtype=np.float64)[interior]
        rgb_mean = pixels.mean(axis=0).astype(np.float32)
        rgb_std = pixels.std(axis=0).astype(np.float32)
    else:
        rgb_mean = np.zeros(3, dtype=np.float32)
        rgb_std = np.zeros(3, dtype=np.float32)
    return {
        "hsv_hist": hsv_histogram(rgb01, interior, bins),
        "rgb_mean": rgb_mean,
        "rgb_std": rgb_std,
        "mask_area_ratio": np.float32(area_ratio),
    }


def resolve_instance_paths(dataset: str, image_root: Path, row: Dict[str, Any]) -> Tuple[Path, Path]:
    """Map one manifest row to its ``(rgb_path, mask_path)`` for a dataset.

    ABO (M3a): ``<image_root>/<image_id>/{orig.jpg, mask.png}`` -- the per-image
    directory built by :mod:`mass_probe.material_pair.abo`.

    PACO (M3b): ``<image_root>/images/<split>/<image_id>.jpg`` and
    ``<image_root>/masks/<image_id>_<ann_id>.png`` -- the layout the plan (M2
    steps c/d) writes.  Provided so the dataset-agnostic core can be reused
    verbatim; M3b confirms the exact PACO column names against the built
    manifest.

    Args:
        dataset: ``"abo"`` or ``"paco"``.
        image_root: Dataset root directory.
        row: One manifest row as a dict.

    Returns:
        ``(rgb_path, mask_path)``.

    Raises:
        ValueError: On an unknown dataset name.
    """
    if dataset == "abo":
        iid = str(row["image_id"])
        base = image_root / iid
        return base / "orig.jpg", base / "mask.png"
    if dataset == "paco":
        iid = str(row["image_id"])
        ann = str(row["ann_id"])
        split = str(row.get("split_s1", row.get("split", "")))
        rgb = image_root / "images" / split / f"{iid}.jpg"
        mask = image_root / "masks" / f"{iid}_{ann}.png"
        return rgb, mask
    raise ValueError(f"unknown dataset {dataset!r} (expected 'abo' or 'paco')")


def _load_rgb_and_mask(
    rgb_path: Path, mask_path: Path, cfg: MaterialPairExtractionConfig
) -> Tuple[torch.Tensor, np.ndarray, np.ndarray, Tuple[int, int]]:
    """Load and resize one instance to a common short-side-512 geometry.

    Returns:
        ``(rgb_norm[1,3,H,W], rgb01[H,W,3] float32, mask_bool[H,W], (gh, gw))``.
        The RGB is normalized for the backbone; ``rgb01`` and ``mask_bool`` are
        the extraction-resolution image and mask for the colour baselines and the
        occupancy map.

    Raises:
        ValueError: If the image and its mask disagree on ``(H, W)``.
    """
    from PIL import Image

    rgb_pil = Image.open(rgb_path).convert("RGB")
    mask_arr = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
    width, height = rgb_pil.size
    if (mask_arr.shape[0], mask_arr.shape[1]) != (height, width):
        raise ValueError(f"{mask_path}: mask {mask_arr.shape} != image {(height, width)}")

    out_h, out_w = compute_target_size(height, width, cfg.short_side, cfg.long_side_max, cfg.size_multiple)
    rgb01_transform = build_rgb_transform((out_h, out_w), mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0))
    rgb01_t = rgb01_transform(rgb_pil)
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    rgb_norm = ((rgb01_t - mean) / std)[None]

    mask_bin = torch.from_numpy((mask_arr > 127).astype(np.float32))[None, None]
    mask_resized = resize_mask_nearest(mask_bin, (out_h, out_w), mode="nearest-exact")[0, 0]

    rgb01 = rgb01_t.permute(1, 2, 0).contiguous().numpy().astype(np.float32)
    mask_bool = mask_resized.numpy() > 0.5
    grid_hw = (out_h // cfg.size_multiple, out_w // cfg.size_multiple)
    return rgb_norm, rgb01, mask_bool, grid_hw


def forward_norm_raw(
    extractor: Dinov3FeatureExtractor, rgb_norm: torch.Tensor
) -> Dict[str, Dict[str, Tuple[torch.Tensor, torch.Tensor]]]:
    """One forward -> per-layer ``norm`` and ``raw`` (patch_tokens, cls_token).

    ``raw`` is the block output ``hidden_states[i + 1]``; ``norm`` is that same
    tensor through the backbone's final LayerNorm (``extractor.final_norm``),
    which is exactly the ``norm=True`` semantics of ``extractor.extract`` -- so
    the ``norm`` stream produced here is bit-identical to the adapter's.

    Args:
        extractor: A frozen :class:`Dinov3FeatureExtractor`.
        rgb_norm: ``[1, 3, H, W]`` normalized image (single instance).

    Returns:
        ``{layer_name: {"norm": (patch[N, D], cls[D]), "raw": (patch[N, D],
        cls[D])}}`` with every tensor ``float32`` and on the backbone device.

    Raises:
        RuntimeError: If the forward does not return ``num_layers + 1`` hidden
            states (the block -> hidden-state mapping would be invalid).
    """
    extractor.assert_frozen()
    device = extractor.device
    batch = rgb_norm.to(device=device, dtype=extractor.model_dtype)
    autocast_dtype = extractor.autocast_dtype
    prefix = extractor.num_prefix_tokens

    out: Dict[str, Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = {}
    with (
        torch.inference_mode(),
        torch.autocast(
            device_type=device.type,
            dtype=autocast_dtype if autocast_dtype is not None else torch.float32,
            enabled=autocast_dtype is not None and device.type in ("cuda", "cpu"),
        ),
    ):
        outputs = extractor.model(pixel_values=batch, output_hidden_states=True)
        hidden_states = outputs.hidden_states
        if hidden_states is None or len(hidden_states) != extractor.num_layers + 1:
            got = None if hidden_states is None else len(hidden_states)
            raise RuntimeError(
                f"expected {extractor.num_layers + 1} hidden states, got {got}; "
                "the block -> hidden_states mapping is no longer valid"
            )
        for index in extractor.layer_indices:
            raw_tokens = hidden_states[index + 1]
            norm_tokens = extractor.final_norm(raw_tokens)
            name = layer_report_name(int(index))
            out[name] = {
                "raw": (
                    raw_tokens[0, prefix:].clone().to(torch.float32),
                    raw_tokens[0, 0].clone().to(torch.float32),
                ),
                "norm": (
                    norm_tokens[0, prefix:].clone().to(torch.float32),
                    norm_tokens[0, 0].clone().to(torch.float32),
                ),
            }
    return out


def _empty_arrays(n_rows: int, spec: ModelSpec, embed_dim: int, hsv_len: int) -> Dict[str, np.ndarray]:
    """Pre-allocate every stored array for a run (row-aligned with the manifest)."""
    arrays: Dict[str, np.ndarray] = {}
    for layer in spec.layer_names:
        for version in ("norm", "raw"):
            for pool in ("meanpool", "bboxpool", "cls"):
                arrays[f"{pool}_{version}_{layer}"] = np.zeros((n_rows, embed_dim), dtype=np.float32)
    for layer in spec.maxpool_layers:
        for version in ("norm", "raw"):
            arrays[f"maxpool_{version}_{layer}"] = np.zeros((n_rows, embed_dim), dtype=np.float32)
    arrays["hsv_hist"] = np.zeros((n_rows, hsv_len), dtype=np.float32)
    arrays["rgb_mean"] = np.zeros((n_rows, 3), dtype=np.float32)
    arrays["rgb_std"] = np.zeros((n_rows, 3), dtype=np.float32)
    arrays["mask_area_ratio"] = np.zeros(n_rows, dtype=np.float32)
    arrays["n_patches"] = np.zeros(n_rows, dtype=np.int32)
    arrays["n_bbox_patches"] = np.zeros(n_rows, dtype=np.int32)
    arrays["effective_area"] = np.zeros(n_rows, dtype=np.float32)
    arrays["valid"] = np.zeros(n_rows, dtype=bool)
    return arrays


def extract_dataset(
    instances: "Any",
    dataset: str,
    image_root: PathLike,
    model: str,
    out_dir: PathLike,
    cfg: Optional[MaterialPairExtractionConfig] = None,
    path_resolver: Optional[Callable[[str, Path, Dict[str, Any]], Tuple[Path, Path]]] = None,
    index_columns: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Extract every representation for every manifest row and write the feature store.

    The instance order of the manifest is preserved verbatim: feature row ``i``
    is manifest row ``i`` (``index.parquet`` records this), so an invalid
    instance keeps its row (flagged ``valid = False``) rather than shifting the
    alignment.

    Args:
        instances: The instance manifest (a ``pandas.DataFrame``).
        dataset: ``"abo"`` or ``"paco"`` (selects the default path resolver).
        image_root: Dataset root passed to the path resolver.
        model: Key into :data:`MODEL_SPECS` (``"vitl16"`` / ``"vitb16"``).
        out_dir: Output directory; ``features.npz`` + ``index.parquet`` +
            ``meta.json`` are written here.
        cfg: Extraction settings; defaults to :class:`MaterialPairExtractionConfig`.
        path_resolver: Override for :func:`resolve_instance_paths` (same signature).
        index_columns: Manifest columns to carry into ``index.parquet`` (default:
            every column that is present, plus the computed ones).

    Returns:
        A metadata dict (also written to ``meta.json``).
    """
    cfg = cfg or MaterialPairExtractionConfig()
    spec = MODEL_SPECS[model]
    resolver = path_resolver or resolve_instance_paths
    root = Path(image_root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = instances.reset_index(drop=True)
    n_rows = len(df)
    if n_rows == 0:
        raise ValueError("empty instance table")

    extractor = Dinov3FeatureExtractor(
        spec.weights_dir,
        device=cfg.device,
        dtype=cfg.torch_autocast_dtype(),
        layer_indices=list(spec.layer_indices),
    )
    embed_dim = extractor.embed_dim
    hsv_len = int(np.prod(cfg.hsv_bins))
    arrays = _empty_arrays(n_rows, spec, embed_dim, hsv_len)

    load_errors: List[Dict[str, Any]] = []
    t0 = time.time()
    for i, row in enumerate(df.to_dict("records")):
        rgb_path, mask_path = resolver(dataset, root, row)
        try:
            rgb_norm, rgb01, mask_bool, grid_hw = _load_rgb_and_mask(rgb_path, mask_path, cfg)
        except Exception as exc:
            load_errors.append({"row": i, "image_id": str(row.get("image_id")), "error": repr(exc)})
            continue

        baselines = color_baseline_features(rgb01, mask_bool, cfg.hsv_bins)
        arrays["hsv_hist"][i] = baselines["hsv_hist"]
        arrays["rgb_mean"][i] = baselines["rgb_mean"]
        arrays["rgb_std"][i] = baselines["rgb_std"]
        arrays["mask_area_ratio"][i] = baselines["mask_area_ratio"]

        mask_t = torch.from_numpy(mask_bool.astype(np.float32))[None, None].to(extractor.device)
        occupancy = patch_occupancy(mask_t, grid_hw).flatten()
        obj_w, bbox_w, n_obj, n_bbox = object_and_bbox_weights(occupancy, grid_hw, cfg.occupancy_threshold)
        arrays["n_patches"][i] = n_obj
        arrays["n_bbox_patches"][i] = n_bbox
        arrays["effective_area"][i] = float(n_obj)
        arrays["valid"][i] = n_obj >= cfg.min_object_patches

        layer_tokens = forward_norm_raw(extractor, rgb_norm)
        obj_w = obj_w.to(extractor.device)
        bbox_w = bbox_w.to(extractor.device)
        for layer, versions in layer_tokens.items():
            for version, (patch_tokens, cls_token) in versions.items():
                mean_pooled, _ = pooled_from_patch_weights(patch_tokens[None], obj_w[None])
                bbox_pooled, _ = pooled_from_patch_weights(patch_tokens[None], bbox_w[None])
                arrays[f"meanpool_{version}_{layer}"][i] = mean_pooled[0].cpu().numpy()
                arrays[f"bboxpool_{version}_{layer}"][i] = bbox_pooled[0].cpu().numpy()
                arrays[f"cls_{version}_{layer}"][i] = cls_token.cpu().numpy()
                if layer in spec.maxpool_layers:
                    arrays[f"maxpool_{version}_{layer}"][i] = masked_max_pool(patch_tokens, obj_w).cpu().numpy()

        if cfg.progress_every and (i + 1) % cfg.progress_every == 0:
            rate = (i + 1) / max(time.time() - t0, 1e-9)
            print(f"  [extract {model}] {i + 1}/{n_rows} rows ({rate:.1f}/s)", flush=True)

    elapsed = time.time() - t0

    n_nan = _count_nans(arrays)
    npz_path = out / "features.npz"
    np.savez(npz_path, **arrays)

    index = _build_index(df, arrays, index_columns)
    index_path = out / "index.parquet"
    index.to_parquet(index_path, index=False)

    meta = {
        "dataset": dataset,
        "model": spec.name,
        "weights_dir": spec.weights_dir,
        "image_root": str(root),
        "n_instances": int(n_rows),
        "n_valid": int(arrays["valid"].sum()),
        "n_invalid": int((~arrays["valid"]).sum()),
        "n_load_errors": len(load_errors),
        "load_errors": load_errors,
        "n_nan_total": int(n_nan),
        "layer_names": list(spec.layer_names),
        "layer_indices": list(spec.layer_indices),
        "maxpool_layers": list(spec.maxpool_layers),
        "embed_dim": int(embed_dim),
        "hsv_bins": list(cfg.hsv_bins),
        "short_side": cfg.short_side,
        "long_side_max": cfg.long_side_max,
        "size_multiple": cfg.size_multiple,
        "occupancy_threshold": cfg.occupancy_threshold,
        "min_object_patches": cfg.min_object_patches,
        "autocast_dtype": cfg.autocast_dtype,
        "elapsed_seconds": round(elapsed, 2),
        "npz_keys": sorted(arrays.keys()),
        "backbone": extractor.describe(),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    return meta


def _count_nans(arrays: Dict[str, np.ndarray]) -> int:
    """Total number of ``NaN`` entries across all floating-point arrays."""
    total = 0
    for value in arrays.values():
        if np.issubdtype(value.dtype, np.floating):
            total += int(np.isnan(value).sum())
    return total


def _build_index(df: "Any", arrays: Dict[str, np.ndarray], index_columns: Optional[Sequence[str]]) -> "Any":
    """Row-aligned ``index.parquet`` frame (manifest columns + computed fields)."""
    import pandas as pd

    if index_columns is None:
        index_columns = list(df.columns)
    index_data: Dict[str, Any] = {"feature_row": np.arange(len(df), dtype=np.int64)}
    for col in index_columns:
        if col in df.columns:
            index_data[col] = df[col].to_numpy()
    index_data["valid"] = arrays["valid"]
    index_data["n_patches"] = arrays["n_patches"]
    index_data["n_bbox_patches"] = arrays["n_bbox_patches"]
    index_data["mask_area_ratio"] = arrays["mask_area_ratio"]
    return pd.DataFrame(index_data)
