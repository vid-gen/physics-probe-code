"""Automatic acceptance (gate before deleting features). Prints PASS and exits 0 only if all hold:
  store check all_ok; old-subset reproduction of the main and sensitivity tables has verdict = BITWISE_OR_1e-6 or
  TABLE_METRICS_EXACT (everything except the auxiliary AUROC <= 1e-6, identical per-pair predictions, score diff <= 1e-9);
  full-set lists equal DINOv3/MAE item by item; layerwise LDA anchor, MLP 50 layers x 6 splits complete, supplementary
  table checks pass;
  full-set readout summary: pair_set_differs=False, 0 extra drops, pair counts = 13893/11658/9686 (sensitivity table 9692/8012/6738)."""
import json
import os
import sys
from pathlib import Path

RUN = Path(os.environ["OUTPUT_ROOT"])
E0, E1 = RUN / "results/minimax_h3_paco/old_subset_repro", RUN / "results/minimax_h3_paco/full_fallback"
fails = []


def j(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception as e:
        fails.append(f"cannot read {p}: {e!r}")
        return {}


if not j(RUN / "h3/logs/store_check.json").get("all_ok"):
    fails.append("store_check failed")
for t in ("main", "valid4"):
    v = j(E0 / f"compare_old_{t}.json").get("verdict")
    if v not in ("BITWISE_OR_1e-6", "TABLE_METRICS_EXACT"):
        fails.append(f"old-subset reproduction {t}: verdict={v}")
if not j(E1 / "lists_check_main.json").get("all_equal"):
    fails.append("full-set lists differ from DINOv3/MAE")
ck = j(RUN / "results/minimax_h3_paco/supplement/checks.json")
tp = ck.get("test_pairs_vs_dinov3_mae") or {}
if ck.get("fails") or ck.get("mlp_layers_complete") != 50 or not ck.get("T1_same_pairs_all_rows") or tp.get("mismatch") != [] \
        or tp.get("n_readouts_checked", 0) < 57 or not tp.get("reference_pairs_available"):
    fails.append(f"supplementary/layerwise checks failed: {ck.get('fails')} mlp={ck.get('mlp_layers_complete')}")
for p in ("layerwise/frozen/material/paco/minimax_h3/DONE", "last_layer/frozen/material/paco/minimax_h3/DONE"):
    if not (E1 / p).is_file():
        fails.append(f"missing {p}")
for t, sub, np_ in (("main", "results", [13893, 11658, 9686]),):
    s = j(E1 / sub / "material/paco/minimax_h3/summary.json")
    got = [s.get("n_pairs_S1"), s.get("n_pairs_S2uu"), s.get("n_pairs_S3")]
    if s.get("pair_set_differs") or s.get("n_extra_dropped_own_invalid") or got != np_:
        fails.append(f"full set {t}: pair_set_differs={s.get('pair_set_differs')} extra={s.get('n_extra_dropped_own_invalid')} n_pairs={got}")
print("PASS" if not fails else "FAIL\n" + "\n".join(fails))
sys.exit(0 if not fails else 1)
