"""Frozen DINOv3 backbone adapter (execution plan sections 5.2 - 5.4).

Why this module loads the *HuggingFace* implementation
------------------------------------------------------
The plan is written against the reference implementation's

    model.get_intermediate_layers(
        x, n=list(range(24)), reshape=False,
        return_class_token=True, return_extra_tokens=True, norm=True,
    )

which returns, per requested 0-based block index ``i``, the triple
``(patch_tokens[B, N, D], cls_token[B, D], extra_tokens[B, R, D])``.

The checkpoints available to this project are HuggingFace ``safetensors``
snapshots with ``DINOv3ViTModel`` key names.  Converting them into the
reference repo's parameter layout would add a silent-failure mode (a wrong or
missing key produces plausible-looking but wrong features) for no scientific
benefit, so the adapter loads them natively with ``AutoModel`` and reproduces
the reference API's *semantics* exactly:

===========================  ==================================================
reference                    HuggingFace equivalent used here
===========================  ==================================================
block output ``i``           ``out.hidden_states[i + 1]``
``x`` after patch/CLS embed  ``out.hidden_states[0]``
``norm=True``                ``model.norm(hidden_states[i + 1])``
token layout                 ``[CLS, R registers, N patches]`` (identical)
===========================  ==================================================

The mapping is verified, not assumed.  ``transformers`` records hidden states
with a forward hook on every ``DINOv3ViTLayer`` (``capture_initial_hidden_state``
prepends the first layer's *input*, i.e. the embedding output) and DINOv3 is
declared with ``capture_outputs(tie_last_hidden_states=False)``, so
``hidden_states`` has ``1 + num_layers`` entries and *none* of them has passed
the final norm, while ``DINOv3ViTModel.forward`` computes
``last_hidden_state = self.norm(encoder_output)``.  The identity

    model.norm(out.hidden_states[-1]) == out.last_hidden_state

is therefore the *golden consistency test* for the ``norm=True`` semantics and
is exposed as :meth:`Dinov3FeatureExtractor.norm_consistency_max_abs_diff`
(exercised by ``tests/test_dinov3_shapes.py`` and the Stage 1 smoke test; it is
exactly ``0.0`` in float32 on this checkpoint pair).

Reference-implementation detail that makes the single ``model.norm`` correct:
``get_intermediate_layers`` applies ``self.norm`` to the whole token sequence
unless ``untie_cls_and_patch_norms`` is set, which neither ``vit_base`` nor
``vit_large`` does — and ``DINOv3ViTModel`` has exactly one final
``nn.LayerNorm`` named ``norm``.

Invariants enforced on every call
---------------------------------
* the backbone is in ``eval()`` mode and **all** parameters have
  ``requires_grad == False`` (plan section 5.4);
* the number of returned layers equals the number of requested layers;
* ``N == (H / patch_size) * (W / patch_size)``;
* ``cls_token`` is ``[B, D]`` and ``registers`` is ``[B, R, D]``.

These are implemented as explicit ``raise`` statements rather than bare
``assert``: ``python -O`` strips ``assert``, and an invariant that silently
disappears under an optimisation flag is not an invariant.

The register-token count is read from the checkpoint config and is **never**
hard-coded.  A checkpoint whose count differs from the released
``num_register_tokens == 4`` stops the run and reports the config (plan section
5.3); it can only be used by passing ``allow_unexpected_register_tokens=True``
explicitly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

import torch
from transformers import AutoModel

from mass_probe.features.transforms import DEFAULT_IMAGE_SIZE

__all__ = [
    "EXPECTED_NUM_REGISTER_TOKENS",
    "Dinov3FeatureExtractor",
    "LayerTokens",
    "layer_report_name",
    "layer_report_names",
]

PathLike = Union[str, Path]

EXPECTED_NUM_REGISTER_TOKENS: int = 4


class LayerTokens(NamedTuple):
    """One transformer block's normalized output, split by token role.

    A ``NamedTuple`` so that the reference API's unpacking style keeps working::

        for patch_tokens, cls_token, extra_tokens in extractor.extract(images):
            ...

    Attributes:
        patch_tokens: ``[B, N, D]``, row-major over the ``(gh, gw)`` patch grid.
        cls_token: ``[B, D]``.
        register_tokens: ``[B, R, D]`` (the reference API's ``extra_tokens``).
    """

    patch_tokens: torch.Tensor
    cls_token: torch.Tensor
    register_tokens: torch.Tensor


def layer_report_name(index: int, base: int = 1, width: int = 2) -> str:
    """Map a 0-based block index to the plan's 1-based report name.

    Plan section 5.2: ``get_intermediate_layers`` indexes blocks from 0, every
    report, figure and metrics table names them from 1 — ``0 -> "L01"``,
    ``23 -> "L24"``.

    Args:
        index: 0-based block index.
        base: First report number (1 per the plan).
        width: Zero-padding width (2 covers every backbone up to 99 blocks).

    Returns:
        e.g. ``"L01"``, ``"L12"``, ``"L24"``.

    Raises:
        ValueError: If ``index`` is negative.
    """
    if index < 0:
        raise ValueError(f"layer index must be >= 0 (0-based block index), got {index}")
    return f"L{index + base:0{width}d}"


def layer_report_names(indices: Sequence[int], base: int = 1, width: int = 2) -> List[str]:
    """Vectorised :func:`layer_report_name`."""
    return [layer_report_name(int(i), base=base, width=width) for i in indices]


class Dinov3FeatureExtractor:
    """Frozen DINOv3 ViT backbone exposing per-block normalized tokens.

    Example:
        >>> extractor = Dinov3FeatureExtractor(weights_dir, device="cuda")  # doctest: +SKIP
        >>> layers = extractor.extract(images)                              # doctest: +SKIP
        >>> patch, cls, registers = layers[-1]                              # doctest: +SKIP

    Args:
        weights_dir: Local HuggingFace snapshot directory of the checkpoint.
        device: Torch device for the backbone; ``"cuda"`` by default.
        dtype: **Autocast** dtype for the forward pass (``torch.bfloat16`` per
            plan section 5.3).  ``None`` disables autocast and runs the model in
            ``model_dtype``, which is what the determinism check uses to get a
            bit-exact float32 reference.
        layer_indices: 0-based block indices to return; ``None`` means every
            block (``range(num_layers)``).
        model_dtype: Dtype the weights are loaded in.  Kept at ``float32``: the
            plan's recipe is fp32 weights + bf16 autocast, not bf16 weights.
        output_dtype: Dtype of the returned tokens.  ``float32`` by default so
            that pooling and probes see a single, well-defined precision
            regardless of the autocast setting; ``None`` keeps whatever the
            forward produced.
        allow_unexpected_register_tokens: Escape hatch for a checkpoint whose
            register-token count is not
            :data:`EXPECTED_NUM_REGISTER_TOKENS`.  Off by default, per plan
            section 5.3.
        attn_implementation: Forwarded to ``AutoModel.from_pretrained``;
            ``None`` lets ``transformers`` choose (SDPA).

    Attributes:
        model: The loaded ``DINOv3ViTModel`` (eval, all parameters frozen).
        num_layers / embed_dim / num_register_tokens / patch_size: Read from the
            checkpoint config, never hard-coded.
        num_prefix_tokens: ``1 + num_register_tokens`` — where patch tokens
            start in the sequence.
        layer_indices: The resolved 0-based block indices.
    """

    def __init__(
        self,
        weights_dir: PathLike,
        device: Union[str, torch.device] = "cuda",
        dtype: Optional[torch.dtype] = torch.bfloat16,
        layer_indices: Optional[Sequence[int]] = None,
        model_dtype: torch.dtype = torch.float32,
        output_dtype: Optional[torch.dtype] = torch.float32,
        allow_unexpected_register_tokens: bool = False,
        attn_implementation: Optional[str] = None,
    ) -> None:
        self.weights_dir = Path(weights_dir)
        if not self.weights_dir.is_dir():
            raise FileNotFoundError(f"DINOv3 weights directory not found: {self.weights_dir}")

        self.device = torch.device(device)
        self.autocast_dtype = dtype
        self.model_dtype = model_dtype
        self.output_dtype = output_dtype

        load_kwargs: Dict[str, Any] = {"dtype": model_dtype, "local_files_only": True}
        if attn_implementation is not None:
            load_kwargs["attn_implementation"] = attn_implementation
        model = AutoModel.from_pretrained(str(self.weights_dir), **load_kwargs)

        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        self.model = model.to(self.device)

        config = self.model.config
        self.model_type: str = str(getattr(config, "model_type", "unknown"))
        self.num_layers: int = int(config.num_hidden_layers)
        self.embed_dim: int = int(config.hidden_size)
        self.num_register_tokens: int = int(getattr(config, "num_register_tokens", 0))
        self.patch_size: int = int(config.patch_size)
        self.num_class_tokens: int = 1
        self.num_prefix_tokens: int = self.num_class_tokens + self.num_register_tokens

        if self.num_register_tokens != EXPECTED_NUM_REGISTER_TOKENS and not allow_unexpected_register_tokens:
            raise ValueError(
                "Unexpected number of DINOv3 register / extra tokens: "
                f"{self.num_register_tokens} (expected {EXPECTED_NUM_REGISTER_TOKENS}).\n"
                f"  checkpoint: {self.weights_dir}\n"
                f"  config: model_type={self.model_type}, num_hidden_layers={self.num_layers}, "
                f"hidden_size={self.embed_dim}, patch_size={self.patch_size}, "
                f"num_register_tokens={self.num_register_tokens}\n"
                "Plan section 5.3 requires stopping here and recording the checkpoint/config rather "
                "than hard-coding the patch-token offset. Pass allow_unexpected_register_tokens=True "
                "only after the deviation has been recorded."
            )

        norm_module = getattr(self.model, "norm", None)
        if not isinstance(norm_module, torch.nn.Module):
            raise AttributeError(
                f"{type(self.model).__name__} has no final-norm submodule 'norm'; "
                f"children are {[name for name, _ in self.model.named_children()]}"
            )
        self.final_norm: torch.nn.Module = norm_module
        self.final_norm_type: str = type(norm_module).__name__

        self.layer_indices: List[int] = self.resolve_layer_indices(layer_indices)

    def resolve_layer_indices(self, layer_indices: Optional[Sequence[int]]) -> List[int]:
        """Validate 0-based block indices, defaulting to every block.

        Raises:
            ValueError: On an empty selection, a duplicate, or an index outside
                ``[0, num_layers)``.
        """
        if layer_indices is None:
            return list(range(self.num_layers))
        indices = [int(i) for i in layer_indices]
        if not indices:
            raise ValueError("layer_indices must not be empty")
        if len(set(indices)) != len(indices):
            raise ValueError(f"layer_indices contains duplicates: {indices}")
        for index in indices:
            if not 0 <= index < self.num_layers:
                raise ValueError(
                    f"layer index {index} is out of range for a {self.num_layers}-block backbone "
                    f"(0-based, valid range 0..{self.num_layers - 1})"
                )
        return indices

    def layer_report_name(self, index: int) -> str:
        """0-based block index -> the plan's 1-based report name (plan 5.2)."""
        if not 0 <= index < self.num_layers:
            raise ValueError(
                f"layer index {index} is out of range for a {self.num_layers}-block backbone "
                f"(0-based, valid range 0..{self.num_layers - 1})"
            )
        return layer_report_name(index)

    def layer_report_names(self, indices: Optional[Sequence[int]] = None) -> List[str]:
        """Report names of ``indices`` (default: the configured selection)."""
        selected = self.layer_indices if indices is None else indices
        return [self.layer_report_name(int(i)) for i in selected]

    def patch_grid(self, image_size: Union[int, Sequence[int]] = DEFAULT_IMAGE_SIZE) -> Tuple[int, int]:
        """Patch grid ``(gh, gw)`` for an image size, checking divisibility."""
        if isinstance(image_size, int):
            height, width = image_size, image_size
        else:
            height, width = int(image_size[0]), int(image_size[1])
        if height % self.patch_size != 0 or width % self.patch_size != 0:
            raise ValueError(f"image size {(height, width)} is not divisible by patch size {self.patch_size}")
        return height // self.patch_size, width // self.patch_size

    def describe(self) -> Dict[str, Any]:
        """JSON-serializable summary of the loaded backbone, for run reports."""
        return {
            "weights_dir": str(self.weights_dir),
            "model_class": type(self.model).__name__,
            "model_type": self.model_type,
            "num_layers": self.num_layers,
            "embed_dim": self.embed_dim,
            "num_register_tokens": self.num_register_tokens,
            "num_class_tokens": self.num_class_tokens,
            "num_prefix_tokens": self.num_prefix_tokens,
            "patch_size": self.patch_size,
            "num_parameters": sum(p.numel() for p in self.model.parameters()),
            "final_norm_module": "norm",
            "final_norm_type": self.final_norm_type,
            "device": str(self.device),
            "model_dtype": str(self.model_dtype),
            "autocast_dtype": str(self.autocast_dtype),
            "output_dtype": str(self.output_dtype),
            "layer_indices": list(self.layer_indices),
            "layer_report_names": self.layer_report_names(),
            "training": bool(self.model.training),
            "any_parameter_requires_grad": any(p.requires_grad for p in self.model.parameters()),
        }

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(weights_dir={str(self.weights_dir)!r}, num_layers={self.num_layers}, "
            f"embed_dim={self.embed_dim}, num_register_tokens={self.num_register_tokens}, "
            f"patch_size={self.patch_size}, device={str(self.device)!r})"
        )

    def assert_frozen(self) -> None:
        """Plan 5.4: the backbone must be in eval mode with no trainable parameter.

        Called at the start of every extraction.  Uses ``raise`` rather than
        ``assert`` so the check survives ``python -O``.
        """
        if self.model.training:
            raise RuntimeError("DINOv3 backbone is in training mode; plan section 5.4 requires model.eval()")
        trainable = [name for name, p in self.model.named_parameters() if p.requires_grad]
        if trainable:
            raise RuntimeError(
                f"DINOv3 backbone has {len(trainable)} trainable parameters "
                f"(first: {trainable[0]}); plan section 5.4 requires a fully frozen backbone"
            )

    def _prepare_images(self, images: torch.Tensor) -> torch.Tensor:
        """Validate and move a normalized image batch onto the backbone device."""
        if not isinstance(images, torch.Tensor):
            raise TypeError(f"images must be a torch.Tensor, got {type(images)!r}")
        if images.dim() != 4:
            raise ValueError(f"images must be [B, 3, H, W], got shape {tuple(images.shape)}")
        if images.shape[1] != 3:
            raise ValueError(f"images must have 3 channels, got shape {tuple(images.shape)}")
        height, width = images.shape[-2], images.shape[-1]
        if height % self.patch_size != 0 or width % self.patch_size != 0:
            raise ValueError(
                f"image size {(height, width)} is not divisible by patch size {self.patch_size}; "
                "the patch grid and therefore the mask occupancy would be ill-defined"
            )
        return images.to(device=self.device, dtype=self.model_dtype, non_blocking=True)

    def _autocast(self) -> Any:
        """Autocast context for the forward pass (no-op when ``dtype`` is None)."""
        return torch.autocast(
            device_type=self.device.type,
            dtype=self.autocast_dtype if self.autocast_dtype is not None else torch.float32,
            enabled=self.autocast_dtype is not None and self.device.type in ("cuda", "cpu"),
        )

    def _materialize(self, tensor: torch.Tensor) -> torch.Tensor:
        """Turn an inference-mode tensor into an ordinary one, casting dtype.

        Tensors produced inside ``torch.inference_mode`` carry a flag that
        forbids them from ever entering an autograd graph.  The features are
        handed to pooling, probes and the feature store, so they are copied out
        here (this call site is outside the ``inference_mode`` block).
        """
        out = tensor if self.output_dtype is None else tensor.to(self.output_dtype)
        return out.clone() if out.is_inference() else out

    def extract(
        self,
        images: torch.Tensor,
        layer_indices: Optional[Sequence[int]] = None,
    ) -> List[LayerTokens]:
        """Per-block normalized tokens, reproducing ``get_intermediate_layers``.

        Equivalent to the reference call in plan section 5.3::

            model.get_intermediate_layers(
                images, n=layer_indices, reshape=False,
                return_class_token=True, return_extra_tokens=True, norm=True,
            )

        Args:
            images: ``[B, 3, H, W]`` **already normalized** by
                :func:`mass_probe.features.transforms.build_rgb_transform`.
                ``H`` and ``W`` must be multiples of ``patch_size``.
            layer_indices: 0-based block indices; ``None`` uses the selection
                fixed at construction time.

        Returns:
            One :class:`LayerTokens` per requested index, in the order given:
            ``patch_tokens[B, N, D]``, ``cls_token[B, D]``,
            ``register_tokens[B, R, D]`` with ``N == (H / p) * (W / p)``.

        Raises:
            RuntimeError: If the backbone is not eval/frozen, or if the forward
                pass does not return the expected number of hidden states.
            ValueError: On a malformed input batch or an unexpected token count.
        """
        self.assert_frozen()
        indices = self.resolve_layer_indices(layer_indices) if layer_indices is not None else self.layer_indices
        batch = self._prepare_images(images)
        grid_h, grid_w = self.patch_grid((batch.shape[-2], batch.shape[-1]))
        expected_patches = grid_h * grid_w

        with torch.inference_mode(), self._autocast():
            outputs = self.model(pixel_values=batch, output_hidden_states=True)
            hidden_states = outputs.hidden_states
            if hidden_states is None:
                raise RuntimeError("output_hidden_states=True did not return hidden states")
            if len(hidden_states) != self.num_layers + 1:
                raise RuntimeError(
                    f"expected {self.num_layers + 1} hidden states (embedding output + one per block), "
                    f"got {len(hidden_states)}; the transformers hidden-state convention changed and the "
                    "block -> hidden_states index mapping in this adapter is no longer valid"
                )
            normed = [self.final_norm(hidden_states[index + 1]) for index in indices]

        layers: List[LayerTokens] = []
        for index, tokens in zip(indices, normed):
            tokens = self._materialize(tokens)
            if tokens.dim() != 3:
                raise ValueError(f"block {index}: expected [B, T, D] tokens, got shape {tuple(tokens.shape)}")
            num_tokens = tokens.shape[1]
            if num_tokens != self.num_prefix_tokens + expected_patches:
                raise ValueError(
                    f"block {index}: expected {self.num_prefix_tokens + expected_patches} tokens "
                    f"(1 CLS + {self.num_register_tokens} registers + {expected_patches} patches for a "
                    f"{grid_h}x{grid_w} grid), got {num_tokens}"
                )
            cls_token = tokens[:, 0]
            register_tokens = tokens[:, 1 : self.num_prefix_tokens]
            patch_tokens = tokens[:, self.num_prefix_tokens :]

            if patch_tokens.shape[1] != expected_patches:
                raise ValueError(
                    f"block {index}: expected {expected_patches} patch tokens "
                    f"({grid_h} x {grid_w}), got {patch_tokens.shape[1]}"
                )
            if patch_tokens.shape[-1] != self.embed_dim:
                raise ValueError(
                    f"block {index}: patch token dim {patch_tokens.shape[-1]} != embed_dim {self.embed_dim}"
                )
            if cls_token.dim() != 2 or cls_token.shape[-1] != self.embed_dim:
                raise ValueError(f"block {index}: cls token has shape {tuple(cls_token.shape)}, expected [B, D]")
            if register_tokens.dim() != 3 or register_tokens.shape[1] != self.num_register_tokens:
                raise ValueError(
                    f"block {index}: register tokens have shape {tuple(register_tokens.shape)}, "
                    f"expected [B, {self.num_register_tokens}, {self.embed_dim}]"
                )
            layers.append(LayerTokens(patch_tokens, cls_token, register_tokens))

        if len(layers) != len(indices):
            raise RuntimeError(f"expected {len(indices)} layer outputs, got {len(layers)}")
        return layers

    def extract_dict(
        self,
        images: torch.Tensor,
        layer_indices: Optional[Sequence[int]] = None,
    ) -> Dict[str, LayerTokens]:
        """:meth:`extract` keyed by the plan's report names (``"L01"``, ...)."""
        indices = self.resolve_layer_indices(layer_indices) if layer_indices is not None else self.layer_indices
        return dict(zip(self.layer_report_names(indices), self.extract(images, layer_indices=indices)))

    def norm_consistency_max_abs_diff(self, images: torch.Tensor) -> float:
        """``max |model.norm(hidden_states[-1]) - last_hidden_state|``.

        This is the proof that "apply the model's final norm to a recorded block
        output" is exactly what ``norm=True`` means for this implementation: the
        model's own last layer, run through this adapter's normalisation path,
        must reproduce the model's own ``last_hidden_state`` bit for bit.

        Args:
            images: ``[B, 3, H, W]`` normalized batch.

        Returns:
            The maximum absolute difference (``0.0`` in float32 on the released
            ViT-B/16 and ViT-L/16 checkpoints).
        """
        self.assert_frozen()
        batch = self._prepare_images(images)
        with torch.inference_mode(), self._autocast():
            outputs = self.model(pixel_values=batch, output_hidden_states=True)
            renormalized = self.final_norm(outputs.hidden_states[-1])
            diff = (renormalized.to(torch.float32) - outputs.last_hidden_state.to(torch.float32)).abs().max()
        return float(diff.item())

    def prenorm_difference_max_abs(self, images: torch.Tensor) -> float:
        """``max |hidden_states[-1] - last_hidden_state|`` (a sanity counter-check).

        A *large* value here confirms that ``hidden_states`` really is the
        pre-final-norm stream, i.e. that
        :meth:`norm_consistency_max_abs_diff` returning ``0`` is meaningful and
        not the trivial consequence of ``hidden_states[-1]`` already being the
        normalized output.
        """
        self.assert_frozen()
        batch = self._prepare_images(images)
        with torch.inference_mode(), self._autocast():
            outputs = self.model(pixel_values=batch, output_hidden_states=True)
            diff = (
                (outputs.hidden_states[-1].to(torch.float32) - outputs.last_hidden_state.to(torch.float32))
                .abs()
                .max()
            )
        return float(diff.item())
