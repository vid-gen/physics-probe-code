"""mass_probe: probing DINOv3 image features for object mass.

Stage 0 provides the reproducibility skeleton only: config loading, run IDs,
seeding, hashing, structured logging and the CLI entry points. Data readers,
feature extraction, probes and evaluation are added in later stages.
"""

from __future__ import annotations

__version__ = "0.1.0"
__all__ = ["__version__"]
