"""MiniMax-H3 all-layer spec (for "--model h3lw:minimax_h3" of 00_extract / run_b1):
differs from the frozen spec (models/minimax_h3.py) only in positions = all 50 block outputs L1..L50 (1-based, no zero
padding; the old candidates L10/L20/L30/L40/L50 keep the same names and values);
the sigma grid keeps all 4 levels 0/0.150/0.255/0.420 (the sigma used by the layerwise readout is only known after the
full-set unified evaluation selects it on validation, so everything is stored at once).
Everything else (side, resize, precision, pooling, noise seeds K=4, validity_position=L50) is unchanged. Same approach as
paper_runs_20261106_layerwise/H/v2f_models/lw_v2f.py."""
import dataclasses

from mass_probe.v2_fair.models import minimax_h3 as _M

_base = _M.SPECS["minimax_h3"]
_extra = dict(_base.extra)
_extra["layerwise"] = "paper_runs_20261112_full_paco: all 50 block outputs L1..L50 (1-based), all 4 sigmas"
SPECS = {"minimax_h3": dataclasses.replace(_base, positions=tuple(f"L{i}" for i in range(1, 51)), extra=_extra)}
build = _M.build
