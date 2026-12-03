"""Soft mask-weighted pooling of DINOv3 patch tokens (execution plan section 6).

The object-level representation of the plan is a *soft* mask-weighted mean over
patch tokens.  A ``H x W`` binary instance mask is area-averaged down to the
``gh x gw`` patch grid, which turns each patch into an occupancy weight
``w_p in [0, 1]``; the object embedding is then

    h_obj = sum_p w_p * H_p / (sum_p w_p + eps).

``sum_p w_p`` is reported as the *effective area* in units of
"patch equivalents" (``mask_pixels / pixels_per_patch`` whenever the image size
divides the grid size exactly).  It is the quantity the plan filters on:
``effective_area >= 4.0`` for the general analysis and ``>= 8.0`` for the
self-rendered primary dataset (see :func:`is_valid`).

Design decisions worth knowing about:

* An **all-zero mask never raises**.  It returns a zero vector together with
  ``effective_area == 0`` so that batched extraction cannot crash on a single
  degenerate sample; the caller is expected to drop the sample with
  :func:`is_valid` instead of silently feeding a zero vector to a probe.
* Masks are resized with **nearest neighbour and never with antialiasing**
  (plan section 5.1); only the RGB stream is resized with a smooth kernel.
* The **core-mask ablation** (plan section 6.3) is supported through
  :func:`erode_mask` and :func:`core_occupancy_mask`.  Both keep the effective
  area observable so a sample whose core shrinks below two patch equivalents
  can be marked invalid (:func:`is_valid_core`) rather than being replaced by a
  zero vector.

All functions are pure, device-agnostic (CPU/CUDA) and free of Python-side
synchronisation, so they can be called inside a feature-extraction loop.
"""

from __future__ import annotations

import math
import warnings
from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

__all__ = [
    "MIN_CORE_EFFECTIVE_AREA",
    "MIN_EFFECTIVE_AREA",
    "NEUTRAL_GRAY_FLOAT",
    "NEUTRAL_GRAY_UINT8",
    "PRIMARY_MIN_EFFECTIVE_AREA",
    "background_mask_from_instances",
    "bbox_from_mask",
    "core_occupancy_mask",
    "crop_and_center_object",
    "erode_mask",
    "expand_bbox",
    "is_valid",
    "is_valid_core",
    "masked_patch_mean",
    "patch_occupancy",
    "pooled_from_patch_weights",
    "resize_mask_nearest",
]

MIN_EFFECTIVE_AREA: float = 4.0

PRIMARY_MIN_EFFECTIVE_AREA: float = 8.0

MIN_CORE_EFFECTIVE_AREA: float = 2.0

NEUTRAL_GRAY_FLOAT: float = 0.5
NEUTRAL_GRAY_UINT8: int = 128

BBox = Tuple[int, int, int, int]
Number = Union[int, float]


def _to_nchw(mask: torch.Tensor, name: str) -> Tuple[torch.Tensor, Tuple[int, ...]]:
    """View a 2D/3D/4D mask as ``[N, C, H, W]`` and return the original shape.

    ``[H, W]`` becomes ``[1, 1, H, W]`` and ``[C, H, W]`` becomes
    ``[1, C, H, W]``.  For a 3D input the leading axis may equally be read as a
    batch axis: every operation in this module acts independently per plane, so
    the interpretation does not change the result.
    """
    if not isinstance(mask, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(mask)!r}")
    if mask.dim() == 2:
        return mask[None, None], tuple(mask.shape)
    if mask.dim() == 3:
        return mask[None], tuple(mask.shape)
    if mask.dim() == 4:
        return mask, tuple(mask.shape)
    raise ValueError(f"{name} must have 2, 3 or 4 dimensions, got shape {tuple(mask.shape)}")


def _check_hw_pair(pair: Sequence[int], name: str = "grid_hw") -> Tuple[int, int]:
    """Validate and unpack a positive ``(height, width)`` pair."""
    if len(pair) != 2:
        raise ValueError(f"{name} must be a (height, width) pair, got {tuple(pair)!r}")
    height, width = int(pair[0]), int(pair[1])
    if height < 1 or width < 1:
        raise ValueError(f"{name} must be positive, got {(height, width)!r}")
    return height, width


def _pooling_dtype(tokens: torch.Tensor, compute_dtype: Optional[torch.dtype]) -> torch.dtype:
    """Pick the accumulation dtype for the weighted sum over patches.

    Half precision is promoted to float32: summing a few hundred fp16 terms
    loses far more precision than the feature store gains in size.
    """
    if compute_dtype is not None:
        return compute_dtype
    if tokens.dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    if not tokens.is_floating_point():
        return torch.float32
    return tokens.dtype


def patch_occupancy(binary_mask: torch.Tensor, grid_hw: Sequence[int]) -> torch.Tensor:
    """Area-average a pixel mask down to per-patch occupancy weights.

    Args:
        binary_mask: Mask with values in ``[0, 1]``, shaped ``[B, 1, H, W]``
            (``[H, W]`` and ``[C, H, W]`` are also accepted).
        grid_hw: Patch grid ``(gh, gw)``, e.g. ``(16, 16)`` for a 256x256 image
            with patch size 16.

    Returns:
        ``[B, C, gh, gw]`` float32 occupancy in ``[0, 1]``; entry ``p`` is the
        fraction of the pixels of patch ``p`` covered by the mask.

    Warns:
        RuntimeWarning: If ``H`` is not a multiple of ``gh`` (or ``W`` of
            ``gw``).  ``adaptive_avg_pool2d`` then uses overlapping windows and
            the result is only approximately an area average.
    """
    gh, gw = _check_hw_pair(grid_hw, "grid_hw")
    work, _ = _to_nchw(binary_mask, "binary_mask")
    height, width = work.shape[-2], work.shape[-1]
    if height % gh != 0 or width % gw != 0:
        warnings.warn(
            f"mask size {(height, width)} is not divisible by grid {(gh, gw)}; "
            "adaptive_avg_pool2d falls back to overlapping windows and the "
            "occupancy is only approximately an area average",
            RuntimeWarning,
            stacklevel=2,
        )
    return F.adaptive_avg_pool2d(work.to(torch.float32), (gh, gw))


def pooled_from_patch_weights(
    patch_tokens: torch.Tensor,
    weights: torch.Tensor,
    eps: float = 1e-6,
    compute_dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Weighted mean of patch tokens for arbitrary per-patch weights.

    This is the shared core of :func:`masked_patch_mean` and of the core-mask
    ablation, where the weights are defined directly on the patch grid rather
    than derived from a pixel mask.

    Args:
        patch_tokens: ``[B, N, D]`` patch tokens (CLS/register tokens removed).
        weights: ``[B, N]`` non-negative weights.
        eps: Denominator floor, so an all-zero weight vector yields the zero
            vector instead of a NaN.
        compute_dtype: Accumulation dtype; defaults to float32 for half-precision
            inputs and to the token dtype otherwise.

    Returns:
        ``(pooled, effective_area)`` with ``pooled`` of shape ``[B, D]`` and
        ``effective_area`` of shape ``[B]`` (float32, ``sum_p w_p``).

    Raises:
        ValueError: If the shapes are not ``[B, N, D]`` / ``[B, N]``, if the
            batch sizes differ, or if the number of weights does not match the
            number of patch tokens.
    """
    if patch_tokens.dim() != 3:
        raise ValueError(f"patch_tokens must be [B, N, D], got shape {tuple(patch_tokens.shape)}")
    if weights.dim() != 2:
        raise ValueError(f"weights must be [B, N], got shape {tuple(weights.shape)}")
    if patch_tokens.shape[0] != weights.shape[0]:
        raise ValueError(
            f"batch size mismatch: patch_tokens {tuple(patch_tokens.shape)} vs weights {tuple(weights.shape)}"
        )
    if patch_tokens.shape[1] != weights.shape[1]:
        raise ValueError(f"patch/mask mismatch: {tuple(patch_tokens.shape)} vs {tuple(weights.shape)}")

    weights_f32 = weights.to(torch.float32)
    effective_area = weights_f32.sum(dim=1)

    dtype = _pooling_dtype(patch_tokens, compute_dtype)
    pooled = torch.einsum("bn,bnd->bd", weights.to(dtype), patch_tokens.to(dtype))
    pooled = pooled / effective_area.to(dtype).clamp_min(eps).unsqueeze(-1)
    return pooled, effective_area


def masked_patch_mean(
    patch_tokens: torch.Tensor,
    binary_mask: torch.Tensor,
    grid_hw: Sequence[int],
    eps: float = 1e-6,
    compute_dtype: Optional[torch.dtype] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Soft mask-weighted mean over patch tokens (plan section 6.1).

    The mask is area-averaged to the patch grid (:func:`patch_occupancy`) and
    used as pooling weights, so patches on the object boundary contribute in
    proportion to how much of them the object actually covers.

    Args:
        patch_tokens: ``[B, N, D]`` patch tokens, ``N == gh * gw``, in row-major
            order (the order ``get_intermediate_layers`` returns).
        binary_mask: ``[B, 1, H, W]`` mask with values in ``[0, 1]``.  Values
            outside that range are *not* checked, because that would force a
            device synchronisation in the extraction loop; binarise upstream.
        grid_hw: Patch grid ``(gh, gw)``.
        eps: Denominator floor for the weighted mean.
        compute_dtype: Accumulation dtype, see :func:`pooled_from_patch_weights`.

    Returns:
        ``(pooled, effective_area)``:

        * ``pooled`` ``[B, D]`` — the object embedding.  For an all-zero mask
          this is exactly the zero vector; the sample is **not** rejected here.
        * ``effective_area`` ``[B]`` float32 — ``sum_p w_p`` in patch
          equivalents.  Filter with :func:`is_valid` before using ``pooled``.

    Raises:
        ValueError: If ``binary_mask`` does not have a single channel, if the
            batch sizes disagree, or if ``N != gh * gw`` ("patch/mask
            mismatch").
    """
    gh, gw = _check_hw_pair(grid_hw, "grid_hw")
    work, orig_shape = _to_nchw(binary_mask, "binary_mask")
    if work.shape[1] != 1:
        raise ValueError(f"binary_mask must have a single channel, got shape {orig_shape}")
    if patch_tokens.dim() != 3:
        raise ValueError(f"patch_tokens must be [B, N, D], got shape {tuple(patch_tokens.shape)}")
    if patch_tokens.shape[0] != work.shape[0]:
        raise ValueError(f"batch size mismatch: patch_tokens {tuple(patch_tokens.shape)} vs mask {orig_shape}")

    occupancy = patch_occupancy(work, (gh, gw))
    weights = occupancy.flatten(1)
    return pooled_from_patch_weights(patch_tokens, weights, eps=eps, compute_dtype=compute_dtype)


def is_valid(
    effective_area: Union[torch.Tensor, Number],
    min_area: float = MIN_EFFECTIVE_AREA,
) -> Union[torch.Tensor, bool]:
    """Whether a pooled object vector is backed by enough patch evidence.

    Args:
        effective_area: ``sum_p w_p`` as returned by :func:`masked_patch_mean`
            (a ``[B]`` tensor or a single number).
        min_area: Threshold in patch equivalents.  ``4.0`` for the general
            analysis, :data:`PRIMARY_MIN_EFFECTIVE_AREA` (``8.0``) for the
            self-rendered primary data.

    Returns:
        A boolean mask of the same shape (or a Python ``bool`` for scalar
        input).  ``effective_area == 0`` — the all-zero-mask case — is always
        invalid.
    """
    if isinstance(effective_area, torch.Tensor):
        return effective_area >= min_area
    return bool(float(effective_area) >= min_area)


def is_valid_core(
    effective_area: Union[torch.Tensor, Number],
    min_area: float = MIN_CORE_EFFECTIVE_AREA,
) -> Union[torch.Tensor, bool]:
    """Validity test for the eroded / core-mask ablation (plan section 6.3).

    Same semantics as :func:`is_valid` with the lower ``2.0`` patch-equivalent
    threshold.  Samples that fail must be recorded as invalid for that ablation;
    they must never be silently substituted by a zero vector.
    """
    return is_valid(effective_area, min_area=min_area)


def background_mask_from_instances(
    target_mask: torch.Tensor,
    reference_mask: torch.Tensor,
) -> torch.Tensor:
    """Background weights ``1 - union(target, reference)`` (variant R7).

    Pooling over this mask gives the leakage / context control representation:
    everything that is neither of the two objects.

    Args:
        target_mask: Mask of the target object, values in ``[0, 1]``.
        reference_mask: Mask of the reference object, same shape and device.

    Returns:
        A floating-point mask of the same shape with values in ``[0, 1]``.
        Integer and boolean inputs are promoted to float32; float64 inputs stay
        float64.

    Raises:
        ValueError: If the two masks have different shapes.
    """
    if tuple(target_mask.shape) != tuple(reference_mask.shape):
        raise ValueError(
            f"target/reference mask shape mismatch: {tuple(target_mask.shape)} vs {tuple(reference_mask.shape)}"
        )
    dtype = target_mask.dtype if target_mask.is_floating_point() else torch.float32
    union = torch.maximum(target_mask.to(dtype), reference_mask.to(dtype)).clamp(0.0, 1.0)
    return 1.0 - union


def resize_mask_nearest(
    mask: torch.Tensor,
    size_hw: Sequence[int],
    mode: str = "nearest-exact",
) -> torch.Tensor:
    """Resize a mask with nearest-neighbour sampling and no antialiasing.

    Plan section 5.1: masks must keep their exact label values, so no smooth
    kernel and no ``antialias`` may ever be applied to them.  The default
    ``"nearest-exact"`` uses the half-pixel convention, which is the one
    ``torchvision.transforms.v2.Resize`` applies to the paired RGB image;
    ``"nearest"`` reproduces the legacy (slightly shifted) OpenCV behaviour.

    Args:
        mask: ``[H, W]``, ``[C, H, W]`` or ``[B, C, H, W]``; binary, soft or an
            integer instance-id map.
        size_hw: Target ``(H_out, W_out)``.
        mode: ``"nearest-exact"`` (default) or ``"nearest"``.

    Returns:
        The resized mask with the input's dtype and leading dimensions.  Every
        output value is one of the input values — no interpolated intermediates
        are created.
    """
    if mode not in ("nearest", "nearest-exact"):
        raise ValueError(f"resize_mask_nearest only supports nearest modes, got {mode!r}")
    out_h, out_w = _check_hw_pair(size_hw, "size_hw")
    work, orig_shape = _to_nchw(mask, "mask")

    if mask.dtype in (torch.int64, torch.float64):
        work_dtype = torch.float64
    else:
        work_dtype = torch.float32
    resized = F.interpolate(work.to(work_dtype), size=(out_h, out_w), mode=mode)
    resized = resized.to(mask.dtype)
    return resized.reshape(tuple(orig_shape[:-2]) + (out_h, out_w))


def erode_mask(binary_mask: torch.Tensor, iterations: int = 1, kernel_size: int = 3) -> torch.Tensor:
    """Morphologically erode a binary mask (core-mask ablation, plan 6.3).

    Erosion is a local minimum, implemented as ``-max_pool2d(-mask)`` so it runs
    on CPU and GPU without a SciPy/OpenCV round-trip.  The area outside the
    image is treated as background (``border_value=0``, as in
    ``scipy.ndimage.binary_erosion``), so an all-ones mask does shrink.

    Args:
        binary_mask: ``[H, W]``, ``[C, H, W]`` or ``[B, C, H, W]`` with values
            in ``{0, 1}``.
        iterations: Number of erosion steps; ``0`` returns a copy.
        kernel_size: Odd side length of the square structuring element.

    Returns:
        The eroded mask, same shape and dtype as the input.

    Raises:
        ValueError: If ``iterations`` is negative or ``kernel_size`` is not a
            positive odd integer.
    """
    if iterations < 0:
        raise ValueError(f"iterations must be >= 0, got {iterations}")
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}")
    if iterations == 0:
        return binary_mask.clone()

    work, orig_shape = _to_nchw(binary_mask, "binary_mask")
    eroded = work.to(torch.float32)
    pad = kernel_size // 2
    for _ in range(iterations):
        negated = F.pad(-eroded, (pad, pad, pad, pad), mode="constant", value=0.0)
        eroded = -F.max_pool2d(negated, kernel_size=kernel_size, stride=1)
    return eroded.to(binary_mask.dtype).reshape(orig_shape)


def core_occupancy_mask(
    occupancy: torch.Tensor,
    threshold: float = 0.75,
    keep_occupancy: bool = False,
) -> torch.Tensor:
    """Select the "core" patches of an occupancy map (plan section 6.3).

    Patches covered at least ``threshold`` are kept, everything else is dropped.
    Pooling over the returned weights therefore ignores boundary patches, which
    are the ones that mix object, background and contact region.

    Args:
        occupancy: Per-patch occupancy in ``[0, 1]``, any shape (typically
            ``[B, 1, gh, gw]`` from :func:`patch_occupancy` or ``[B, N]``).
        threshold: Minimum occupancy to count as core; ``0.75`` per the plan.
        keep_occupancy: If True the surviving patches keep their occupancy value
            (soft weighting inside the core); if False they get weight ``1`` so
            that the resulting effective area is exactly the *number* of core
            patches, which is what the ``< 2 patch equivalents`` invalidity rule
            counts.

    Returns:
        A float tensor of the same shape as ``occupancy``.
    """
    dtype = occupancy.dtype if occupancy.is_floating_point() else torch.float32
    core = (occupancy >= threshold).to(dtype)
    if keep_occupancy:
        core = core * occupancy.to(dtype)
    return core


def bbox_from_mask(mask: torch.Tensor, threshold: float = 0.5) -> Optional[BBox]:
    """Tight bounding box of a mask.

    Args:
        mask: ``[H, W]`` (leading singleton dimensions are accepted).
        threshold: Pixels with ``mask >= threshold`` belong to the object.

    Returns:
        ``(x1, y1, x2, y2)`` with ``x2``/``y2`` **exclusive** (numpy slice
        convention), or ``None`` if the mask is empty.
    """
    plane = mask
    while plane.dim() > 2 and plane.shape[0] == 1:
        plane = plane[0]
    if plane.dim() != 2:
        raise ValueError(f"mask must reduce to [H, W], got shape {tuple(mask.shape)}")

    occupied = plane >= threshold
    rows = torch.any(occupied, dim=1)
    cols = torch.any(occupied, dim=0)
    if not bool(rows.any()):
        return None

    row_idx = torch.nonzero(rows, as_tuple=False).flatten()
    col_idx = torch.nonzero(cols, as_tuple=False).flatten()
    y1 = int(row_idx[0].item())
    y2 = int(row_idx[-1].item()) + 1
    x1 = int(col_idx[0].item())
    x2 = int(col_idx[-1].item()) + 1
    return (x1, y1, x2, y2)


def expand_bbox(bbox: BBox, pad_ratio: float = 0.10, square: bool = True) -> BBox:
    """Grow a bounding box by ``pad_ratio`` on every side (plan R8).

    Each side is moved outwards by ``pad_ratio * side_length`` of the
    corresponding axis, i.e. a 10% ratio turns a ``w x h`` box into a
    ``1.2w x 1.2h`` box.  With ``square=True`` the shorter axis is then grown
    symmetrically to the longer one, so resizing the crop to a square output
    does not distort the object's aspect ratio.

    The returned box may extend beyond the image; :func:`crop_and_center_object`
    fills the outside with the neutral grey instead of clamping, which would
    shift the object off-centre.

    Args:
        bbox: ``(x1, y1, x2, y2)``, ``x2``/``y2`` exclusive.
        pad_ratio: Relative padding per side; must be ``>= 0``.
        square: Make the result square around the padded box's centre.

    Returns:
        The expanded ``(x1, y1, x2, y2)``, integer valued (outward rounded).
    """
    if pad_ratio < 0:
        raise ValueError(f"pad_ratio must be >= 0, got {pad_ratio}")
    x1, y1, x2, y2 = (float(v) for v in bbox)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"bbox must have positive extent, got {bbox!r}")

    pad_x = pad_ratio * (x2 - x1)
    pad_y = pad_ratio * (y2 - y1)
    x1, x2 = x1 - pad_x, x2 + pad_x
    y1, y2 = y1 - pad_y, y2 + pad_y

    if square:
        side = max(x2 - x1, y2 - y1)
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        x1, x2 = cx - 0.5 * side, cx + 0.5 * side
        y1, y2 = cy - 0.5 * side, cy + 0.5 * side

    return (
        int(math.floor(x1)),
        int(math.floor(y1)),
        int(math.ceil(x2)),
        int(math.ceil(y2)),
    )


def _resolve_fill(
    fill_value: Optional[Union[Number, Sequence[Number]]],
    channels: int,
    dtype: torch.dtype,
) -> Tuple[float, ...]:
    """Resolve the background fill to one float per channel."""
    if fill_value is None:
        default = NEUTRAL_GRAY_FLOAT if dtype.is_floating_point else float(NEUTRAL_GRAY_UINT8)
        return (default,) * channels
    if isinstance(fill_value, (int, float)):
        return (float(fill_value),) * channels
    values = tuple(float(v) for v in fill_value)
    if len(values) != channels:
        raise ValueError(f"fill_value has {len(values)} entries but the image has {channels} channels")
    return values


def crop_and_center_object(
    rgb: torch.Tensor,
    mask: torch.Tensor,
    pad_ratio: float = 0.10,
    fill_value: Optional[Union[Number, Sequence[Number]]] = None,
    out_size: Sequence[int] = (256, 256),
    square: bool = True,
    threshold: float = 0.5,
    antialias: bool = True,
) -> Optional[torch.Tensor]:
    """Target object-centred crop with a blanked background (variant R8).

    Pipeline (plan section 6.2, R8): replace everything outside the mask by a
    single neutral grey, take the mask's bounding box, expand it by
    ``pad_ratio`` (square by default), and resize to ``out_size``.  The crop
    therefore removes absolute position, the reference object and almost all
    interaction context, which is exactly what makes it a *localisation
    ablation* rather than a primary input.

    Args:
        rgb: ``[C, H, W]`` image.  Floating dtypes are assumed to be in
            ``[0, 1]``, integer dtypes in ``[0, 255]``.
        mask: ``[H, W]`` (or ``[1, H, W]``) mask of the target object.
        pad_ratio: Bounding-box padding per side, ``0.10`` per the plan.
        fill_value: Background value; ``None`` selects the neutral grey for the
            image dtype (``0.5`` for float, ``128`` for integer).  A scalar or
            one value per channel.
        out_size: Output ``(H, W)``, ``(256, 256)`` per the plan.
        square: Pad the box to a square before resizing (no aspect distortion).
        threshold: Mask binarisation threshold.
        antialias: Antialias the RGB resize.  This concerns the *image* only;
            masks are never resized with a smooth kernel (see
            :func:`resize_mask_nearest`).

    Returns:
        The crop, same dtype as ``rgb`` and shape ``[C, *out_size]``, or
        ``None`` if the mask is empty (there is no object to centre on — the
        caller must record the sample as invalid).

    Raises:
        ValueError: If the shapes are wrong or the image and mask disagree on
            ``H``/``W``.
    """
    if rgb.dim() != 3:
        raise ValueError(f"rgb must be [C, H, W], got shape {tuple(rgb.shape)}")
    plane = mask
    while plane.dim() > 2 and plane.shape[0] == 1:
        plane = plane[0]
    if plane.dim() != 2:
        raise ValueError(f"mask must reduce to [H, W], got shape {tuple(mask.shape)}")
    if plane.shape != rgb.shape[-2:]:
        raise ValueError(f"image/mask size mismatch: {tuple(rgb.shape)} vs {tuple(plane.shape)}")

    bbox = bbox_from_mask(plane, threshold=threshold)
    if bbox is None:
        return None
    out_h, out_w = _check_hw_pair(out_size, "out_size")
    x1, y1, x2, y2 = expand_bbox(bbox, pad_ratio=pad_ratio, square=square)
    box_h, box_w = y2 - y1, x2 - x1

    channels = rgb.shape[0]
    fill = _resolve_fill(fill_value, channels, rgb.dtype)
    fill_tensor = torch.tensor(fill, dtype=torch.float32, device=rgb.device).view(channels, 1, 1)

    binary = (plane >= threshold).to(torch.float32)[None]
    composited = rgb.to(torch.float32) * binary + fill_tensor * (1.0 - binary)

    canvas = fill_tensor.expand(channels, box_h, box_w).clone()
    src_x1, src_y1 = max(x1, 0), max(y1, 0)
    src_x2, src_y2 = min(x2, rgb.shape[-1]), min(y2, rgb.shape[-2])
    if src_x2 > src_x1 and src_y2 > src_y1:
        canvas[:, src_y1 - y1 : src_y2 - y1, src_x1 - x1 : src_x2 - x1] = composited[
            :, src_y1:src_y2, src_x1:src_x2
        ]

    resized = F.interpolate(
        canvas[None],
        size=(out_h, out_w),
        mode="bilinear",
        align_corners=False,
        antialias=antialias,
    )[0]

    if rgb.dtype.is_floating_point:
        return resized.to(rgb.dtype)
    info = torch.iinfo(rgb.dtype)
    return resized.round().clamp_(info.min, info.max).to(rgb.dtype)
