"""LTX-2.5 single-image specs for the full-PACO re-run, used through the frozen 00_extract.py hook
``--model ltxfb_v2f:<spec>``.  The ONLY change against the frozen extraction is the material zero-hard-token fallback
switch, applied in-process and only when the spec carries
extra["material_zero_hard_fallback"] == "max_cover":

  * instances with >= 1 patch of occupancy >= 0.5 ("hard" patch): weights = hard patches, bit-for-bit as before;
  * instances with 0 hard patches: weights = the patch(es) with the highest occupancy (ties -> mean of the tied
    patches; zero-occupancy patches never count).  (The frozen code pools these rows over every patch with occ > 0;
    those rows were then dropped as invalid, so their vectors were never used.)
  * n_hard, occ_sum and the store "valid" column (n_hard >= 1) are written exactly as before; the readout switch
    (fbpatch.py, env LTX_ZERO_HARD_FALLBACK=max_cover) turns rows with n_hard == 0 and occ_sum > 0 into valid rows.
    Rows with occ_sum == 0 (mask entirely off the grid / mask load error) stay invalid.

Specs (spec.name is always "ltx25_22b", so readout model names, union rules and spec.extra are unchanged):
  all            = registry ltx25_22b with positions = every block L1..L48 (x the unchanged sigma grids: mass
                   0/0.150/0.255/0.420/0.671, material 0/0.150/0.255/0.420) + fallback.  ONE extraction holds every key
                   any protocol needs (candidate-layer keys L10/L19/L29/L38/L48 x sigma, layerwise L1..L48 at any sigma);
                   protocol-specific key sets are symlink views (env.sh mkview) read with run_frozen_fb.py LTX_KEY_VIEW=1.
  all_nofb       = same without fallback (used for mass136, where the material fallback is irrelevant)
  v2f            = registry ltx25_22b (L10/L19/L29/L38/L48 x sigma grid) + fallback
  v2f_nofb       = registry ltx25_22b unchanged (smoke comparison only)
  lw_s<sigma>    = paper_runs_20261106_layerwise lw_v2f spec (L1..L48), single sigma, + fallback
  lw_s<sigma>_nofb = same without fallback (smoke comparison only)
"""
from __future__ import annotations

import dataclasses
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

FALLBACK_EXTRA = {
    "material_zero_hard_fallback": "max_cover",
    "material_zero_hard_fallback_rule": ("n_hard>=1: hard(occ>=0.5) patches (unchanged); n_hard==0: argmax-occupancy "
                                         "patch(es), ties averaged, occ==0 never counts; store valid column unchanged "
                                         "(n_hard>=1); readout switch LTX_ZERO_HARD_FALLBACK=max_cover"),
    "full_paco_run": "paper_runs_20261112_full_paco (LTX-2.5 run)",
}


def install_maxcover_patch():
    from mass_probe.v2_fair import common as C
    import torch

    if getattr(C, "_full_paco_maxcover", False):
        return
    orig = C.material_object_weights

    def material_object_weights_maxcover(masks, grid_hw, threshold=C.MATERIAL_OCCUPANCY_THRESHOLD):
        occ = C.patch_occupancy(masks.to(torch.float32), grid_hw).flatten(1)
        hard = (occ >= threshold).to(torch.float32)
        n_hard = hard.sum(dim=1)
        mx = occ.max(dim=1, keepdim=True).values
        top = ((occ == mx) & (mx > 0)).to(torch.float32)
        w = torch.where((n_hard == 0).unsqueeze(1), top, hard)
        return w, n_hard.to(torch.int32), occ.sum(dim=1)

    material_object_weights_maxcover.__wrapped_orig__ = orig
    C.material_object_weights = material_object_weights_maxcover
    C._full_paco_maxcover = True
    print("[ltxfb_v2f] material zero-hard fallback = max_cover installed (common.material_object_weights patched "
          "in-process)", flush=True)


def _v2f(fallback: bool):
    from mass_probe.v2_fair import registry
    s = registry.get_spec("ltx25_22b")
    if not fallback:
        return s
    return dataclasses.replace(s, extra={**dict(s.extra), **FALLBACK_EXTRA})


def _lw(sigma: float, fallback: bool):
    import lw_v2f
    s = lw_v2f.make_spec("ltx25_22b")
    extra = dict(s.extra)
    if abs(sigma - 0.42) > 1e-12:
        extra["layerwise"] = ("paper_runs_20261106_layerwise: all block outputs, 1-based; single sigma "
                              f"{sigma} (val-selected by the v2_fair readout on the full PACO set)")
    if fallback:
        extra.update(FALLBACK_EXTRA)
    return dataclasses.replace(s, noise_grid=(sigma,), noise_grid_material=(sigma,), extra=extra)


def _all(fallback: bool):
    s = _v2f(fallback)
    extra = dict(s.extra)
    extra["all_blocks"] = "paper_runs_20261112_full_paco: positions = every block output L1..L48 (1-based), sigma grids unchanged"
    return dataclasses.replace(s, positions=tuple(f"L{l}" for l in range(1, 49)), extra=extra)


class _LazySpecs(dict):
    def __missing__(self, k):
        if k == "all":
            v = _all(True)
        elif k == "all_nofb":
            v = _all(False)
        elif k == "v2f":
            v = _v2f(True)
        elif k == "v2f_nofb":
            v = _v2f(False)
        elif k.startswith("lw_s"):
            body = k[4:]
            fb = not body.endswith("_nofb")
            v = _lw(float(body.replace("_nofb", "")), fb)
        else:
            raise KeyError(k)
        self[k] = v
        return v


SPECS = _LazySpecs()


def build(spec, device: str = "cuda:0"):
    if spec.name != "ltx25_22b":
        raise KeyError(spec.name)
    if (spec.extra or {}).get("material_zero_hard_fallback") == "max_cover":
        install_maxcover_patch()
    from mass_probe.v2_fair.models import ltx25
    return ltx25.build(spec, device)
