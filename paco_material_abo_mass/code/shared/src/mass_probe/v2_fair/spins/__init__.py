"""Fair rerun: ABO spins alignment for image / diffusion models.

Modules:

* :mod:`.io`        -- manifest (6934 main-set spins, e9097095 dropped), frame files, fused masks F, shard plan
                       (functions copied from v1 ``scripts/78_extract_abo_spins_wan.py``; source noted per function).
* :mod:`.geometry`  -- GPU decode + geometry ``native`` / ``src256`` -> model input in [0, 1] + token coverage.
* :mod:`.reps`      -- ctrl1 / ctrl2A pooled vectors from per-frame token grids (v1 spins_clips rule).
* :mod:`.readout`   -- parameterised v1 scripts/81 key loop (no MODEL / POSITIONS / SINGLE_FRAME_DIR hard-coding).
* :mod:`.bootstrap` -- the v1 scripts/82 GPU bootstrap functions (loaded from the v1 file, not copied).
"""

PROTOCOL_VERSION = "v2_fair"
GEOMS: tuple[str, ...] = ("native", "src256")
REPS: tuple[str, ...] = ("ctrl1", "ctrl2A")
