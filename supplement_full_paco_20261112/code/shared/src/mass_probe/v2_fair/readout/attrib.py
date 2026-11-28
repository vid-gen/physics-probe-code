"""Attribution of v1 -> v2 rank / value changes (used by the README and v1_to_v2_rank_changes.csv).

For each (model, task), the v2 - v1 metric difference is split sequentially into additive parts (all computable from
the v2 stores; no v1 store needed):

Mass (LOCO MAE_log2):
  v1                                                       = v1 table (v1 features, v1 selected key, v1 readout backend)
  a = v2 features @ v1-equivalent key, v1 readout backend  -> Δfeatures/protocol = a - v1 (geometry, pooling, precision, σ grid, weights, ...)
  b = v2 features @ v1-equivalent key, GPU backend         -> Δbackend@v1key = b - a (non-zero only for the 17 models whose v1 used sklearn lsqr)
  v2 = v2 features @ v2 selected key, GPU backend (v2 table) -> Δkey selection = v2 - b
  Also reported: the "readout backend / alpha tie" column: GPU - sklearn on the same v2 selected key (and the number
  of folds with a different alpha).
Material (S2uu R3 bacc; the GPU and CPU implementations of R3 differ by <= 1e-12 per pair score, so the backend
contributes 0):
  a = v2 features @ v1-equivalent key, v1 drop set (mode=v1)   -> Δfeatures/protocol = a - v1
  b = v2 features @ v1-equivalent key, v2 global drop set      -> Δdrop set = b - a
  v2 = v2 selected key, v2 global drop set (v2 table)          -> Δkey selection = v2 - b
v1-equivalent key: image encoders = same layer number; diffusion / flow = same position + nearest v2 σ (v1 flow
models σ = t/1000; the DDPM t of SD1.5/2.1 and DiT is converted by equal SNR to σ_eq = 1/(1+sqrt(abar/(1-abar)))),
approximate mappings are noted in v1eq_note.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .stores import parse_key

V1_MASS_BACKEND = {m: "sklearn" for m in (
    "dinov2_vitl14", "dinov3_vits16", "dinov3_vitb16", "dinov3_vitl16", "dinov3_vith16plus", "dinov3_vit7b16",
    "siglip2_base_512", "siglip2_so400m_512", "siglip2_so400m_naflex", "qwen25vl_7b_vision", "sam_vith", "sam3",
    "moge2_vitl", "mae_vitl16", "sd15_unet", "sd21_unet", "dit_xl2")}
V1_MASS_BACKEND.update({m: "gpu" for m in ("vggt_1b", "flux_schnell", "sit_xl2", "sit_xl2_repa", "sd35_medium",
                                           "wan21_1p3b")})

DDPM_SCHEDULE = {"sd15_unet": ("scaled_linear", 0.00085, 0.012), "sd21_unet": ("scaled_linear", 0.00085, 0.012),
                 "dit_xl2": ("linear", 1e-4, 0.02)}


def ddpm_sigma_eq(t: int, kind: str, b0: float, b1: float, n: int = 1000) -> float:
    if t <= 0:
        return 0.0
    betas = (np.linspace(b0 ** 0.5, b1 ** 0.5, n) ** 2) if kind == "scaled_linear" else np.linspace(b0, b1, n)
    abar = np.cumprod(1.0 - betas)[int(t)]
    snr = abar / (1.0 - abar)
    return float(1.0 / (1.0 + np.sqrt(snr)))


def _pos_norm(p: str) -> str:
    m = re.fullmatch(r"([A-Za-z]+)0*(\d+)", p)
    return f"{m.group(1)}{int(m.group(2))}" if m else p


def v1_equivalent_key(model: str, v1_key: str, v2_keys: Sequence[str]) -> Tuple[Optional[str], str]:
    """v1 selected key -> closest key in the v2 candidate set. Returns (key or None, note)."""
    if not isinstance(v1_key, str) or not v1_key:
        return None, "no corresponding v1 row"
    pos1, t1, unit1 = parse_key(v1_key)
    cands = [(k, *parse_key(k)) for k in v2_keys]
    same = [c for c in cands if _pos_norm(c[1]) == _pos_norm(pos1)]
    if not same:
        return None, f"position {pos1} not in the v2 candidate set"
    if unit1 == "none":
        noiseless = [c for c in same if c[2] == 0.0]
        return (noiseless[0][0], "same layer") if noiseless else (None, "no noiseless key")
    if unit1 == "t":
        if model in DDPM_SCHEDULE:
            sig = ddpm_sigma_eq(int(t1), *DDPM_SCHEDULE[model])
            how = f"DDPM t={int(t1)} → σ_eq={sig:.3f}"
        else:
            sig = t1 / 1000.0
            how = f"σ=t/1000={sig:.3f}"
    else:
        sig, how = t1, f"σ={t1:.3f}"
    best = min(same, key=lambda c: (abs(c[2] - sig), c[2]))
    exact = abs(best[2] - sig) < 5e-4
    return best[0], how + (" -> same σ" if exact else f" -> nearest v2 σ={best[2]:.3f} (approx.)")


def counterfactual_ranks(values: Dict[str, float], lower_is_better: bool) -> Dict[str, int]:
    """Ranks of the same set of models under one hypothetical scenario (1 = best; nan ranked last)."""
    items = [(m, v) for m, v in values.items()]
    key = (lambda mv: (not np.isfinite(mv[1]), mv[1] if lower_is_better else -mv[1]))
    return {m: i + 1 for i, (m, _) in enumerate(sorted(items, key=key))}


def main_cause(parts: Dict[str, float], labels: Dict[str, str]) -> str:
    """The part with the largest absolute value (|Δ| < 1e-9 ignored)."""
    fin = {k: v for k, v in parts.items() if v is not None and np.isfinite(v) and abs(v) >= 1e-9}
    if not fin:
        return "-"
    k = max(fin, key=lambda x: abs(fin[x]))
    return labels.get(k, k)


def summarize_alpha_mismatch(gpu_alphas: Dict[str, float], sk_alphas: Dict[str, float]) -> List[str]:
    return sorted(c for c in gpu_alphas if c in sk_alphas and gpu_alphas[c] != sk_alphas[c])
