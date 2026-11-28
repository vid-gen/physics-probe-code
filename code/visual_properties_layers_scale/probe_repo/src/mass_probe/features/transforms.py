"""Input preprocessing for the frozen DINOv3 backbone (execution plan section 5.1).

The plan pins the official DINOv3 LVD-1689M transform::

    v2.Compose([
        v2.ToImage(),
        v2.Resize((256, 256), antialias=True),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

Two properties matter downstream and are enforced here rather than left to the
call site:

* **RGB and mask share the geometry.**  Both streams are resized to the same
  ``(H, W)``; the RGB stream uses a smooth antialiased kernel, the mask stream
  uses nearest neighbour with antialiasing explicitly forbidden
  (:func:`mass_probe.features.mask_pooling.resize_mask_nearest`), so instance
  labels survive the resize unchanged.  Masks are never normalized.
* **The checkpoint's own preprocessing is verified, not assumed.**
  :func:`check_preprocessor_config` reads ``preprocessor_config.json`` from a
  weights directory and compares mean / std / resample / rescale against the
  plan.  A mean/std mismatch is *severe*: it would silently shift the input
  distribution of a frozen backbone, so it is reported as such instead of being
  papered over.  A size mismatch is not severe — the released checkpoints
  advertise ``224x224`` while DINOv3 is resolution-flexible (RoPE patch
  coordinates are recomputed per input), and the plan deliberately runs at
  ``256x256`` so that the patch grid is exactly ``16x16``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch
from torchvision.transforms import v2

from mass_probe.features.mask_pooling import resize_mask_nearest

__all__ = [
    "DEFAULT_IMAGE_SIZE",
    "DEFAULT_RESIZE",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "PLAN_RESAMPLE_BILINEAR",
    "PLAN_RESCALE_FACTOR",
    "PreprocessorCheck",
    "build_mask_transform",
    "build_rgb_transform",
    "check_preprocessor_config",
    "denormalize_rgb",
    "load_preprocessor_config",
    "patch_grid_hw",
]

PathLike = Union[str, Path]

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

DEFAULT_IMAGE_SIZE: int = 256
DEFAULT_RESIZE: Tuple[int, int] = (DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE)

PLAN_RESAMPLE_BILINEAR: int = 2

PLAN_RESCALE_FACTOR: float = 1.0 / 255.0

_FLOAT_TOL: float = 1e-8


def build_rgb_transform(
    size: Sequence[int] = DEFAULT_RESIZE,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    antialias: bool = True,
) -> v2.Compose:
    """Build the official DINOv3 RGB transform (plan section 5.1).

    Args:
        size: Target ``(H, W)``.  ``(256, 256)`` per the plan; both the primary
            data and MOVi are already square, so no aspect ratio is changed.
        mean: Per-channel mean, ImageNet statistics by default.
        std: Per-channel standard deviation.
        antialias: Antialias the resize.  Always ``True`` for RGB; the *mask*
            stream must never use it (see :func:`build_mask_transform`).

    Returns:
        A ``torchvision.transforms.v2.Compose`` that accepts a PIL image, a
        numpy array or a ``uint8``/float tensor and returns a normalized
        ``float32`` ``[3, H, W]`` tensor.

    Note:
        ``v2.ToDtype(..., scale=True)`` maps ``uint8`` ``[0, 255]`` to
        ``[0, 1]`` and leaves an already-float input untouched, so a float
        tensor handed in must already be in ``[0, 1]``.
    """
    height, width = _hw_pair(size, "size")
    return v2.Compose(
        [
            v2.ToImage(),
            v2.Resize((height, width), antialias=antialias),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=tuple(float(m) for m in mean), std=tuple(float(s) for s in std)),
        ]
    )


def build_mask_transform(
    size: Sequence[int] = DEFAULT_RESIZE,
    mode: str = "nearest-exact",
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Build the mask counterpart of :func:`build_rgb_transform`.

    Masks keep their exact label values: nearest-neighbour sampling, no
    antialiasing, no normalization (plan section 5.1).  The geometry is the same
    as for RGB, so a pixel at ``(y, x)`` in the resized image corresponds to the
    same pixel in the resized mask.

    Args:
        size: Target ``(H, W)`` — must match the RGB transform.
        mode: ``"nearest-exact"`` (half-pixel convention, matching
            ``v2.Resize``) or ``"nearest"`` (legacy OpenCV convention).

    Returns:
        A callable mapping a ``[H, W]`` / ``[C, H, W]`` / ``[B, C, H, W]`` mask
        to the resized mask with the input dtype preserved.
    """
    height, width = _hw_pair(size, "size")

    def transform(mask: torch.Tensor) -> torch.Tensor:
        return resize_mask_nearest(mask, (height, width), mode=mode)

    return transform


def denormalize_rgb(
    images: torch.Tensor,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    clamp: bool = True,
) -> torch.Tensor:
    """Invert :func:`build_rgb_transform`'s normalization, for visualization.

    Args:
        images: ``[..., 3, H, W]`` normalized image tensor.
        mean: The mean that was subtracted.
        std: The standard deviation that was divided by.
        clamp: Clamp the result back into ``[0, 1]`` (rounding and the resize
            can push a few pixels marginally outside).

    Returns:
        A float tensor in ``[0, 1]`` with the same shape as ``images``.
    """
    if images.shape[-3] != len(mean):
        raise ValueError(f"images must be [..., C, H, W] with C == {len(mean)}, got {tuple(images.shape)}")
    mean_t = torch.as_tensor(tuple(float(m) for m in mean), dtype=torch.float32, device=images.device)
    std_t = torch.as_tensor(tuple(float(s) for s in std), dtype=torch.float32, device=images.device)
    shape = (-1, 1, 1)
    out = images.to(torch.float32) * std_t.view(shape) + mean_t.view(shape)
    return out.clamp(0.0, 1.0) if clamp else out


def patch_grid_hw(size: Sequence[int] = DEFAULT_RESIZE, patch_size: int = 16) -> Tuple[int, int]:
    """Patch grid ``(gh, gw)`` for an image size, checking exact divisibility.

    Args:
        size: Image ``(H, W)``.
        patch_size: ViT patch size (16 for every backbone in this project).

    Returns:
        ``(H // patch_size, W // patch_size)``.

    Raises:
        ValueError: If ``H`` or ``W`` is not a multiple of ``patch_size``.  A
            non-integer grid would make the mask-occupancy area average
            approximate, which the plan forbids.
    """
    height, width = _hw_pair(size, "size")
    if patch_size < 1:
        raise ValueError(f"patch_size must be positive, got {patch_size}")
    if height % patch_size != 0 or width % patch_size != 0:
        raise ValueError(f"image size {(height, width)} is not divisible by patch size {patch_size}")
    return height // patch_size, width // patch_size


def _hw_pair(pair: Sequence[int], name: str) -> Tuple[int, int]:
    if isinstance(pair, int):
        return int(pair), int(pair)
    if len(pair) != 2:
        raise ValueError(f"{name} must be a (height, width) pair, got {tuple(pair)!r}")
    height, width = int(pair[0]), int(pair[1])
    if height < 1 or width < 1:
        raise ValueError(f"{name} must be positive, got {(height, width)!r}")
    return height, width


def load_preprocessor_config(weights_dir: PathLike) -> Dict[str, Any]:
    """Read ``preprocessor_config.json`` from a HuggingFace weights directory.

    Raises:
        FileNotFoundError: If the file is missing — the checkpoint's own
            preprocessing must be verifiable, never guessed.
    """
    path = Path(weights_dir) / "preprocessor_config.json"
    if not path.is_file():
        raise FileNotFoundError(f"preprocessor_config.json not found in {weights_dir}")
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise TypeError(f"preprocessor_config.json must contain an object, got {type(config)!r}: {path}")
    return config


@dataclass
class PreprocessorCheck:
    """Result of comparing a checkpoint's preprocessing against plan 5.1.

    Attributes:
        weights_dir: The directory that was checked.
        checkpoint_mean / checkpoint_std: What the checkpoint advertises.
        checkpoint_size: ``(H, W)`` the checkpoint advertises (``None`` if the
            entry is missing or not a square/height-width mapping).
        plan_mean / plan_std / plan_size: What the plan pins.
        severe_mismatches: Differences that change the input *distribution* of
            the frozen backbone (mean, std, rescale factor).  Non-empty means:
            stop and investigate.
        benign_mismatches: Differences that are deliberate and understood — in
            practice only the advertised resolution (224 vs the project's 256).
        matches: Fields that agree.
    """

    weights_dir: str
    checkpoint_mean: Optional[List[float]]
    checkpoint_std: Optional[List[float]]
    checkpoint_size: Optional[Tuple[int, int]]
    plan_mean: Tuple[float, float, float]
    plan_std: Tuple[float, float, float]
    plan_size: Tuple[int, int]
    severe_mismatches: List[str] = field(default_factory=list)
    benign_mismatches: List[str] = field(default_factory=list)
    matches: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when nothing that affects the input distribution differs."""
        return not self.severe_mismatches

    def as_dict(self) -> Dict[str, Any]:
        """JSON-serializable view, for the run report."""
        return {
            "weights_dir": self.weights_dir,
            "checkpoint_mean": self.checkpoint_mean,
            "checkpoint_std": self.checkpoint_std,
            "checkpoint_size": list(self.checkpoint_size) if self.checkpoint_size else None,
            "plan_mean": list(self.plan_mean),
            "plan_std": list(self.plan_std),
            "plan_size": list(self.plan_size),
            "severe_mismatches": list(self.severe_mismatches),
            "benign_mismatches": list(self.benign_mismatches),
            "matches": list(self.matches),
            "ok": self.ok,
        }


def check_preprocessor_config(
    weights_dir: PathLike,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    size: Sequence[int] = DEFAULT_RESIZE,
    tol: float = 1e-6,
) -> PreprocessorCheck:
    """Compare a checkpoint's ``preprocessor_config.json`` against plan 5.1.

    The plan is authoritative for the implementation; this function exists so
    that a divergence is *recorded* rather than discovered later as an
    unexplained metric shift.

    Args:
        weights_dir: HuggingFace snapshot directory of the checkpoint.
        mean: Plan mean.
        std: Plan standard deviation.
        size: Plan resize target.
        tol: Absolute tolerance for the float comparisons.

    Returns:
        A :class:`PreprocessorCheck`.  ``severe_mismatches`` lists mean / std /
        rescale differences (these change what the frozen backbone sees);
        ``benign_mismatches`` lists the rest, notably the advertised
        ``image_size``, which DINOv3 is designed to vary.
    """
    config = load_preprocessor_config(weights_dir)
    plan_mean = tuple(float(m) for m in mean)
    plan_std = tuple(float(s) for s in std)
    plan_size = _hw_pair(size, "size")

    ckpt_mean = _as_float_list(config.get("image_mean"))
    ckpt_std = _as_float_list(config.get("image_std"))
    ckpt_size = _as_size(config.get("size"))

    check = PreprocessorCheck(
        weights_dir=str(weights_dir),
        checkpoint_mean=ckpt_mean,
        checkpoint_std=ckpt_std,
        checkpoint_size=ckpt_size,
        plan_mean=plan_mean,
        plan_std=plan_std,
        plan_size=plan_size,
    )

    _compare_vector(check, "image_mean", ckpt_mean, plan_mean, tol, severe=True)
    _compare_vector(check, "image_std", ckpt_std, plan_std, tol, severe=True)

    rescale = config.get("rescale_factor")
    if config.get("do_rescale") and rescale is not None:
        if abs(float(rescale) - PLAN_RESCALE_FACTOR) <= _FLOAT_TOL:
            check.matches.append("rescale_factor == 1/255 (v2.ToDtype(float32, scale=True))")
        else:
            check.severe_mismatches.append(
                f"rescale_factor: checkpoint {rescale} vs plan {PLAN_RESCALE_FACTOR} (1/255)"
            )

    if ckpt_size is None:
        check.benign_mismatches.append("size: checkpoint does not advertise a height/width pair")
    elif ckpt_size == plan_size:
        check.matches.append(f"size == {plan_size}")
    else:
        check.benign_mismatches.append(
            f"size: checkpoint {ckpt_size} vs plan {plan_size} — DINOv3 recomputes RoPE patch "
            "coordinates per input, and the plan runs at 256 so the patch grid is exactly 16x16"
        )

    resample = config.get("resample")
    if resample is None:
        check.benign_mismatches.append("resample: not advertised by the checkpoint")
    elif int(resample) == PLAN_RESAMPLE_BILINEAR:
        check.matches.append("resample == bilinear (v2.Resize default)")
    else:
        check.benign_mismatches.append(
            f"resample: checkpoint {resample} vs plan {PLAN_RESAMPLE_BILINEAR} (PIL bilinear)"
        )

    if config.get("do_center_crop"):
        check.severe_mismatches.append("do_center_crop is enabled in the checkpoint but the plan does not crop")
    if config.get("do_normalize") is False:
        check.severe_mismatches.append("do_normalize is disabled in the checkpoint but the plan normalizes")

    return check


def _as_float_list(value: Any) -> Optional[List[float]]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return [float(value)]
    try:
        return [float(v) for v in value]
    except (TypeError, ValueError):
        return None


def _as_size(value: Any) -> Optional[Tuple[int, int]]:
    if isinstance(value, dict):
        if "height" in value and "width" in value:
            return int(value["height"]), int(value["width"])
        if "shortest_edge" in value:
            edge = int(value["shortest_edge"])
            return edge, edge
        return None
    if isinstance(value, int):
        return value, value
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return int(value[0]), int(value[1])
    return None


def _compare_vector(
    check: PreprocessorCheck,
    name: str,
    actual: Optional[Sequence[float]],
    expected: Sequence[float],
    tol: float,
    severe: bool,
) -> None:
    target = check.severe_mismatches if severe else check.benign_mismatches
    if actual is None:
        target.append(f"{name}: not advertised by the checkpoint (plan: {list(expected)})")
        return
    if len(actual) != len(expected):
        target.append(f"{name}: checkpoint has {len(actual)} entries, plan has {len(expected)}")
        return
    deltas = [abs(float(a) - float(e)) for a, e in zip(actual, expected)]
    if max(deltas) <= tol:
        check.matches.append(f"{name} == {list(expected)}")
    else:
        target.append(f"{name}: checkpoint {list(actual)} vs plan {list(expected)} (max |delta| = {max(deltas):.3g})")
