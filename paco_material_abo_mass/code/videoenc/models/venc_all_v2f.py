"""All-layer version of the single-image video-encoder specs (this rerun; same approach as the layer-wise lw_v2f.py specs).
= the same-named spec in v2f_models/venc_v2f.py, with positions changed to every block output (1-based, L01..L<n>);
everything else (side, resize, precision, single-image input, pooling, extra incl. exclude_from_invalid_union) is unchanged,
and the key names and values of the old 4 candidate layers are bitwise identical.
One extraction stores all needed layers: 4 candidate layers (unified evaluation / per-layer table / reproduction / sensitivity),
the last layer, and all layers (layer-wise probing).
"""
import dataclasses

import venc_v2f
from mass_probe.v2_fair.common import candidate_layers, layer_key

NAMES = ("videomaev2_g", "videoprism_l")


def make_spec(name):
    s = venc_v2f.SPECS[name]
    L = int(s.extra["num_layers"])
    assert tuple(s.positions) == tuple(layer_key(l) for l in candidate_layers(L))
    extra = dict(s.extra)
    extra["candidate_positions_v2_fair"] = list(s.positions)
    extra["all_layers"] = "paper_runs_20261112_full_paco videoenc: positions = every block output L01..L%02d (one extraction)" % L
    return dataclasses.replace(s, positions=tuple(layer_key(l) for l in range(1, L + 1)), extra=extra)


SPECS = {n: make_spec(n) for n in NAMES}
build = venc_v2f.build
