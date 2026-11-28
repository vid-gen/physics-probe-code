#!/bin/bash
set -uo pipefail
M=$1; KEYS=$2; LAST=$3; NL=$4
ROOT=${DATA_ROOT}; D=${OUTPUT_ROOT}; V=$D/videoenc; VC=${SUPP_CODE}/videoenc
R=$D/results/paco_full_$M; RP=$D/results/paco_repro_$M; F=$D/features/$M
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}" && conda activate diffusion_encoder
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 MASS_PROBE_ROOT=$ROOT
cd $V/wd
python $VC/summarize_videoenc.py --model $M --frozen $R/frozen --mlp $R/mlp --keys $KEYS --out-dir $R/summary || exit 5
python $VC/summarize_videoenc.py --model $M --frozen $RP/frozen --mlp $RP/mlp --keys $KEYS --out-dir $RP/summary || exit 5
python $VC/summarize_extra.py --model $M --root $R --last $LAST --nlayers $NL || exit 5
for kd in $R/mlp/paco/$M/L*; do k=$(basename $kd); for sp in S1 S2_f0 S2_f1 S2_f2 S2_f3 S3; do
  s=$kd/$sp; d=$R/heads/material_mlp/paco/$M/$k/$sp; mkdir -p $d
  cp -r $s/weights $s/unit.json $s/hyperparams.csv $d/ 2>/dev/null
done; done
mkdir -p $R/fallback $R/store_meta $R/code
cp $F/fallback_rows.csv $F/zero_cover_rows.csv $F/split_report.json $R/fallback/ 2>/dev/null
for k in ${KEYS//,/ }; do cp $F/fbmax/paco_material/$M/$k/meta.json $R/store_meta/meta_fbmax_$k.json 2>/dev/null; \
  cp $F/orig/paco_material/$M/$k/meta.json $R/store_meta/meta_orig_$k.json 2>/dev/null; done
rsync -a --exclude __pycache__ $VC/ $R/code/
python - "$M" "$KEYS" "$R" "$RP" "$NL" <<'PY'
import json, sys
from pathlib import Path
m, keys, R, RP, NL = sys.argv[1], sys.argv[2].split(","), Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5])
chk = {}
s = json.loads((R / "frozen/material/paco" / m / "summary.json").read_text())
chk["frozen_done"] = (R / "frozen/material/paco" / m / "DONE").is_file()
chk["pair_set_same_as_main_board"] = (s["pair_set_differs"] is False) and s["n_extra_dropped_own_invalid"] == 0
dc = json.loads((R / "dataset/dataset_check.json").read_text()); chk["dataset_all_equal_to_dinov3_mae"] = bool(dc["ALL_EQUAL"])
units = [R / "mlp/paco" / m / ("L%02d" % l) / sp for l in range(1, NL + 1) for sp in ("S1", "S2_f0", "S2_f1", "S2_f2", "S2_f3", "S3")]
chk["mlp_units_done"] = all((u / "DONE").is_file() and not (u / "FAILED").exists() for u in units)
chk["frozen_heads_saved"] = all(any((R / "heads" / t / m).rglob("head.npz")) for t in ("material_paco", "material_paco_lastlayer", "material_paco_layerwise", "material_paco_valid4"))
for t in ("lastlayer", "layerwise", "valid4"):
    chk[f"{t}_done"] = (R / t / "material/paco" / m / "DONE").is_file()
chk["valid4_rule_unchanged_min_hard4"] = json.loads((R / "valid4/material/paco" / m / "summary.json").read_text()).get("min_hard") == 4
chk["mlp_heads_saved"] = all(any((R / "heads/material_mlp/paco" / m / ("L%02d" % l) / sp / "weights").glob("*")) for l in range(1, NL + 1) for sp in ("S1", "S3"))
rc = json.loads((RP / "repro_check.json").read_text()); chk["repro_pass_or_override"] = bool(rc["PASS"] or rc.get("override"))
chk["fallback_used_in_used_instances"] = dc["new"].get("n_used_fallback_in_used_instances")
ok = all(v for k, v in chk.items() if k != "fallback_used_in_used_instances")
(R / "ACCEPT_AUTO.json").write_text(json.dumps({"PASS": ok, **chk}, indent=1)); print(json.dumps({"PASS": ok, **chk}))
sys.exit(0 if ok else 5)
PY
rc=$?
mkdir -p $R/logs; cp $D/logs/*_${M}_*.log $R/logs/ 2>/dev/null
exit $rc
