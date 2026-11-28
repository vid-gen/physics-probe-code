"""Pairwise object-comparison probe: shared data-construction utilities.

This sub-package implements the *data layer* of the pairwise object-comparison
study (plan ``plans/pairwise_object_comparison_probe_plan.txt``, tasks D2a/D2b).
Given a single image with two or more instance masks it produces

* an **object table** (one row per (image, object) with mask, depth and, where
  available, material), and
* **pair tables** answering the two study questions -- Q1 "same material?"
  (symmetric) and Q2 "which object is closer?" (antisymmetric).

Only the readers that are needed by D2a live here:

* :mod:`mass_probe.pair_compare.datasets` -- NYU-labeled (HF parquet) and
  MOVi-A object extraction, plus the shared geometry (short-side-512 patch
  occupancy, bbox / centroid) and label en/decoding.
* :mod:`mass_probe.pair_compare.pairs` -- the dataset-agnostic pair builder:
  image-hash splitting, seeded a/b ordering, class balancing and the per-image
  ``K`` cap.

Nothing in this package imports the DINOv3 backbone; feature extraction is D3.
"""

from __future__ import annotations

__all__: list[str] = []
