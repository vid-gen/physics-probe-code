"""Put one MiniMax-H3 material readout result through the same table functions as the main board
(summary.material_leaderboard, frozen code unchanged): bootstrap 95% interval of the unseen-material LDA balanced accuracy,
rank (if ranked), and the 9 numbers in the same format as Table 3.
Method: build a new results root whose material/paco/ holds read-only symlinks to the 23 main-board result rows plus a
symlink to this H3 result.
usage: python summarize.py --h3-dir <.../material/paco/minimax_h3> --out <dir> [--naflex] [--valid4]"""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(os.environ["PROBE_REPO"])
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, os.path.join(os.environ["PROBE_REPO"], "scripts/h3_ltx25/naflex"))
os.environ.setdefault("MASS_PROBE_ROOT", os.environ.get("DATA_ROOT", ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h3-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--naflex", action="store_true")
    ap.add_argument("--valid4", action="store_true")
    a = ap.parse_args()
    if a.naflex:
        import naflex_rule

        naflex_rule.apply()
    from mass_probe.v2_fair.readout import summary as SU

    out = Path(a.out)
    root = out / "lb_root"
    pdir = root / "material/paco"
    pdir.mkdir(parents=True, exist_ok=True)
    src = REPO / ("results/v2_fair/valid4" if a.valid4 else "results/v2_fair") / "material/paco"
    for d in sorted(src.iterdir()):
        if (d / "DONE").is_file() and d.name != "minimax_h3" and not (pdir / d.name).exists():
            (pdir / d.name).symlink_to(d)
    if (pdir / "minimax_h3").is_symlink():
        (pdir / "minimax_h3").unlink()
    (pdir / "minimax_h3").symlink_to(Path(a.h3_dir).resolve())
    df = SU.material_leaderboard(root, "paco")
    df.to_csv(out / "leaderboard_paco.csv", index=False)
    r = df[df.model == "minimax_h3"].iloc[0].to_dict()
    s = json.loads((Path(a.h3_dir) / "summary.json").read_text())
    table3 = {"unseen_material": [s.get("S2uu_R0_mean"), s.get("S2uu_R1_mean"), s.get("S2uu_R3_mean")],
              "seen_material": [s.get("S1_R0_bacc"), s.get("S1_R1_bacc"), s.get("S1_R3_bacc")],
              "same_category_pairs": [s.get("S3_R0_bacc"), s.get("S3_R1_bacc"), s.get("S3_R3_bacc")]}
    res = {"selected_key": r["selected_key"], "val_bacc_R3_S2_mean": r["val_bacc_R3_S2_mean"],
           "S2uu_R3_mean": r["S2uu_R3_mean"], "S2uu_R3_ci95": [r["S2uu_R3_ci95_low"], r["S2uu_R3_ci95_high"]],
           "ranked": bool(r["ranked"]), "rank": int(r["rank"]), "n_ranked": int(df.ranked.sum()),
           "pair_set_differs": bool(r["pair_set_differs"]), "n_extra_dropped_own_invalid": r["n_extra_dropped_own_invalid"],
           "n_pairs": [s.get("n_pairs_S1"), s.get("n_pairs_S2uu"), s.get("n_pairs_S3")],
           "table3_cos_logit_lda": table3, "naflex": a.naflex, "valid4": a.valid4}
    (out / "h3_summary.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))
    print(json.dumps(res, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
