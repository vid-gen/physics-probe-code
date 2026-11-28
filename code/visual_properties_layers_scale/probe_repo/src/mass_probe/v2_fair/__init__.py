"""Unified fair-rerun pipeline (protocol v2_fair).

* :mod:`.common`   -- geometry (letterbox), pooling (mass: soft occupancy; material: hard 0.5 + fallback), validity,
                       candidate-layer rules, store read/write and done markers.
* :mod:`.registry` -- auto-discovers ``SPECS`` and ``build`` of every model module under :mod:`.models`.
* :mod:`.models`   -- one file per model family.
* :mod:`.spins`    -- ABO spins alignment.

Entry script: scripts/v2_fair/00_extract.py.
"""

PROTOCOL_VERSION = "v2_fair"
