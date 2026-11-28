"""DINOv3 feature extraction, mask pooling and representation construction.

Implemented modules:

* ``mask_pooling`` - soft mask-weighted patch pooling and mask algebra (plan 6).
* ``transforms`` - the official DINOv3 RGB transform, the nearest-neighbour mask
  transform, and the checkpoint preprocessing check (plan 5.1).
* ``dinov3_adapter`` - the frozen backbone, returning per-block normalized
  patch / CLS / register tokens (plan 5.2 - 5.4).

Planned modules (later stages): ``representations``, ``extract``.

Nothing is imported eagerly here: ``dinov3_adapter`` pulls in ``transformers``
and a CUDA context, which the pure-CPU parts of the package must not pay for.
Import the submodule you need directly, e.g.::

    from mass_probe.features.dinov3_adapter import Dinov3FeatureExtractor
"""
