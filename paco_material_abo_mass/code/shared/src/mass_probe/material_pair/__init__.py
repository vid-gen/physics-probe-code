"""ABO / PACO *material-pair* study: data construction and pairing (plan M1/M2).

This sub-package answers "does a frozen DINOv3 token carry *material* -- not the
material *name* -- as a transferable similarity?".  It never asks the model to
name a material; it hands two mask-pooled object vectors and asks "same material
or not?".  This ``__init__`` intentionally imports nothing heavy so that the
pure-logic pairing layer (:mod:`mass_probe.material_pair.pairs`) can be unit
tested without OpenCV / torch / SAM3 on the path.

Modules
-------
* :mod:`mass_probe.material_pair.abo` -- ABO census (``parse_material_full`` over
  every listing), material-balanced instance selection, mask reuse / SAM3 /
  flood-fill segmentation, QC, and the instance manifest + audit collages (M1).
* :mod:`mass_probe.material_pair.pairs` -- dataset-agnostic *cross-image* pair
  construction for the three splits S1 (seen material), S2 (held-out material,
  4 folds) and S3 (category-controlled), with the four load-bearing invariants
  guaranteed here, not left to chance (see that module's docstring).
"""

from __future__ import annotations

__all__: list[str] = []
