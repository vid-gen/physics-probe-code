"""bootstrap_ci (Table 1 part): bootstrap 95% CIs for the Table-1 visual rows, using the frozen v2_fair CI code
(readout.ci: mass = per-image bootstrap of |log2 err| B=2000 seed 0; material = image-cluster (dyadic) bootstrap of
balanced accuracy, per-fold bacc averaged, B=2000 seed 0) on the saved per-sample predictions.

Rows / metrics: ABO mass in-domain ("Random") and LOCO ("Cat. out") MAE_log2 of the ridge-selected key;
ABO and PACO material R3 (LDA) seen = S1 and material-out = S2 unseen-unseen (ABO folds 0-3, PACO 0-2);
also R0 (cosine), R1 (logistic) on the same pairs, and R4 (MLP, T/results/single_image_material_mlp) where available.
usage: python t1_ci.py --out T/results/bootstrap_ci/table1_ci.csv
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("DATA_ROOT", ""))
T = Path(os.environ.get("OUTPUT_ROOT", "")) / "paper_runs_20261105"
sys.path.insert(0, str(Path(os.environ.get("PROBE_REPO", "")) / "src"))
os.environ.setdefault("MASS_PROBE_ROOT", str(ROOT))
import numpy as np
import pandas as pd
from mass_probe.v2_fair.readout.ci import DyadicFoldBootstrap, mass_mae_ci
from mass_probe.v2_fair.readout.config import S2_UU_FOLDS

FROZEN = ROOT / "diffusion_encoder/summary_tables/v_next/results_v2_fair"
W5 = Path(os.environ.get("OUTPUT_ROOT", "")) / "generative_sf/work/results/v2_fair"
MINE = T / "results/single_image_v2f"
MLP = T / "results/single_image_material_mlp"

ROWS = [
    ("DINOv3 ViT-L/16", "dinov3_vitl16", FROZEN, ""),
    ("MAE ViT-L/16", "mae_vitl16", FROZEN, ""),
    ("SigLIP 2 Base (512)", "siglip2_base_512", FROZEN, ""),
    ("Qwen2.5-VL-7B (visual)", "qwen25vl_7b_vision", FROZEN, ""),
    ("FLUX.1-schnell", "flux_schnell", FROZEN, ""),
    ("LTX-2.5 (video)", "ltx25_22b", FROZEN, "coarse 16x16 material grid: own pair subset, unranked"),
    ("WoW-1-Wan-1.3B", "wow_1p3b", W5, ""),
    ("Cosmos-Predict2.5-2B", "cosmos25_2b", W5, ""),
    ("V-JEPA 2.1 ViT-L", "vjepa21_vitl", MINE, "new (video_encoders_single_image)"),
    ("VideoMAEv2 ViT-g", "videomaev2_g", MINE, "new (video_encoders_single_image)"),
    ("VideoPrism-L", "videoprism_l", MINE, "new (video_encoders_single_image)"),
    ("Qwen3-VL-8B (vision tower)", "qwen3vl_8b_vis", MINE, "new (video_encoders_single_image)"),
    ("VGGT-1B", "vggt_1b", FROZEN, ""),
    ("SAM3", "sam3", FROZEN, ""),
    ("MoGe-2 ViT-L", "moge2_vitl", FROZEN, ""),
    ("V-JEPA 2.1 ViT-B", "vjepa21_vitb", MINE, "scale"),
    ("V-JEPA 2.1 ViT-g", "vjepa21_vitg", MINE, "scale"),
    ("V-JEPA 2.1 ViT-G", "vjepa21_vitG", MINE, "scale"),
    ("DINOv3 ViT-L/16 random init", "dinov3_vitl16_rand", MINE, "random_init_controls"),
    ("V-JEPA 2.1 ViT-L random init", "vjepa21_vitl_rand", MINE, "random_init_controls"),
    ("VGGT-1B random init", "vggt_1b_rand", MINE, "random_init_controls"),
    ("pixels 16x16 patches", "pixel_patch16", MINE, "pixel_baselines"),
    ("pixels 32x32 global", "pixel_img32", MINE, "pixel_baselines mass only"),
    ("pixels 32x32 global PCA256", "pixel_img32_pca256", MINE, "pixel_baselines mass only"),
]


def mass_row(d: Path):
    sel = json.loads((d / "selected.json").read_text())
    key = sel["selected_key"]
    pred = pd.read_parquet(d / "keys" / key / "predictions_per_image.parquet")
    out = {"mass_key": key}
    for proto, tag in (("in_domain_test", "random"), ("loco", "catout")):
        p = pred[pred.protocol == proto].sort_values("row_id", kind="stable")
        if p.empty:
            continue
        ci = mass_mae_ci(p["abs_err_log2"].to_numpy(np.float64))
        out.update({f"abo_mass_{tag}": ci.point, f"abo_mass_{tag}_lo": ci.lo, f"abo_mass_{tag}_hi": ci.hi,
                    f"abo_mass_{tag}_n": int(len(p))})
    return out


def _boot_ci(p: pd.DataFrame):
    b = DyadicFoldBootstrap(p.image_id_a.astype(str).to_numpy(), p.image_id_b.astype(str).to_numpy(),
                            p.fold.to_numpy(), p.label.to_numpy())
    return b.ci(p.pred.to_numpy())


def material_preds(d: Path, ds: str, readout: str, which: str) -> pd.DataFrame:
    p = pd.read_parquet(d / "predictions.parquet")
    p = p[p.readout == readout]
    if which == "seen":
        p = p[p.split_name == "S1"]
    else:
        p = p[(p.test_kind == "unseen_unseen") & (p.fold.isin(S2_UU_FOLDS[ds]))]
    return p.sort_values(["fold", "pair_id"], kind="stable").reset_index(drop=True)


def mlp_preds(model: str, ds: str, key: str, which: str) -> pd.DataFrame:
    base = MLP / ds / model / key
    if which == "seen":
        f = base / "S1" / "predictions.parquet"
        return pd.read_parquet(f) if f.is_file() else pd.DataFrame()
    parts = []
    for k in S2_UU_FOLDS[ds]:
        f = base / f"S2_f{k}" / "predictions.parquet"
        if not f.is_file():
            return pd.DataFrame()
        q = pd.read_parquet(f)
        parts.append(q[q.test_kind == "unseen_unseen"])
    p = pd.concat(parts, ignore_index=True)
    return p.sort_values(["fold", "pair_id"], kind="stable").reset_index(drop=True)


def material_row(d: Path, ds: str, model: str):
    sel = json.loads((d / "selected.json").read_text())
    summ = json.loads((d / "summary.json").read_text()) if (d / "summary.json").is_file() else {}
    out = {f"{ds}_mat_key": sel["selected_key"], f"{ds}_pair_set_differs": bool(summ.get("pair_set_differs", False))}
    for readout, tag in (("R3", "lda"), ("R0", "cos"), ("R1", "logreg")):
        for which in ("seen", "matout"):
            p = material_preds(d, ds, readout, which)
            if p.empty:
                continue
            ci = _boot_ci(p)
            out.update({f"{ds}_{which}_{tag}": ci.point, f"{ds}_{which}_{tag}_lo": ci.lo,
                        f"{ds}_{which}_{tag}_hi": ci.hi, f"{ds}_{which}_n": int(len(p))})
    for which in ("seen", "matout"):
        p = mlp_preds(model, ds, sel["selected_key"], which)
        if not p.empty:
            ci = _boot_ci(p)
            out.update({f"{ds}_{which}_mlp": ci.point, f"{ds}_{which}_mlp_lo": ci.lo, f"{ds}_{which}_mlp_hi": ci.hi})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(T / "results/bootstrap_ci/table1_ci.csv"))
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    recs = []
    for disp, model, root, note in ROWS:
        if a.only and model not in a.only.split(","):
            continue
        r = {"row": disp, "model": model, "results_root": str(root), "note": note}
        d = root / "mass136" / model
        if (d / "DONE").is_file():
            r.update(mass_row(d))
        for ds in ("abo", "paco"):
            d = root / "material" / ds / model
            if (d / "DONE").is_file():
                r.update(material_row(d, ds, model))
        recs.append(r)
        print(f"[t1_ci] {model}: " + ", ".join(f"{k}={v:.3f}" for k, v in r.items()
                                               if isinstance(v, float) and not k.endswith(("_lo", "_hi"))), flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(recs).to_csv(out, index=False)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
