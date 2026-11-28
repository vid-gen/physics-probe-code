#!/usr/bin/env bash
set -uo pipefail
source ${PROBE_REPO}/scripts/v2_fair_drivers/generative/env_generative.sh
r=$1
case $r in wow_1p3b) ENV_EX=wow_probe;; cosmos25_2b) ENV_EX=cosmos_probe;; *) echo "bad model $r"; exit 2;; esac
ST=$GEN_RUN/state; mkdir -p $ST $GEN_RUN/work/reports
V2F=$GEN_RUN/work/features/v2_fair; V2R=$GEN_RUN/work/results/v2_fair
SMK=$GEN_RUN/work_s0/features/v2_fair_smoke
UNION=$C/data/manifests/material_invalid_union_v2.json; UNION4=$C/data/manifests/material_invalid_union_v2_valid4.json
PY_EX=${CONDA_ENVS:-$HOME/miniforge3/envs}/$ENV_EX/bin/python; PY_RO=${CONDA_ENVS:-$HOME/miniforge3/envs}/diffusion_encoder/bin/python
log() { echo "[w5_sf $r $(date '+%F %T') gpu=${CUDA_VISIBLE_DEVICES:-?}] $*"; }
step() {
  local n=$1; shift
  [ -f $ST/sf_${r}_$n.ok ] && { log "skip $n (ok)"; return 0; }
  log "start $n: $*"; local t0=$SECONDS
  ( cd $C && /usr/bin/time -f "[maxrss_kb]%M" "$@" ); local rc=$?
  log "end $n rc=$rc $((SECONDS-t0))s"
  [ $rc = 0 ] && touch $ST/sf_${r}_$n.ok
  return $rc
}
ext() {
  local out=$1 rep=$2; shift 2
  for bs in 0 4 1; do
    $PY_EX $C/scripts/v2_fair/00_extract.py --model $r --task mass136 abo_material paco_material "$@" --out-root $out \
      --device cuda:0 --num-workers 4 --report $rep --batch-size $bs && return 0
    log "00_extract failed with --batch-size $bs"
  done
  return 1
}
export -f ext log; export r PY_EX C
step smoke bash -c "ext $SMK $GEN_RUN/work/reports/sf_smoke_$r.json --limit 20" || exit 1
step smoke_check $PY_RO ${PROBE_REPO}/scripts/v2_fair_drivers/generative/sf_checks.py sf-store --root $SMK --model $r --smoke || exit 1
step extract bash -c "ext $V2F $GEN_RUN/work/reports/sf_extract_$r.json" || exit 1
step store_check $PY_RO ${PROBE_REPO}/scripts/v2_fair_drivers/generative/sf_checks.py sf-store --root $V2F --model $r || exit 1
step v2f_root $PY_RO ${PROBE_REPO}/scripts/v2_fair_drivers/generative/prepare_v2f_root.py $V2R || exit 1
RO="$PY_RO ${PROBE_REPO}/scripts/v2_fair_drivers/generative/run_frozen.py $C/scripts/v2_fair/e_r_run_readout.py --models $r --features-root $V2F"
sw() { echo "env V2F_SAVE_HEADS=$HEADS/$1 V2F_SAVE_HEADS_WHICH=$2 V2F_SAVE_HEADS_TAG=$1"; }
step ro_mass $(sw single_frame_mass mass) $RO --tasks mass --out-root $V2R --log $V2R/readout_log_mass_$r.txt || exit 1
for t in abo paco; do
  step ro_$t $(sw material_$t material) $RO --tasks $t --union $UNION --out-root $V2R --log $V2R/readout_log_material_${t}_$r.txt || exit 1
  step ro_${t}_valid4 $(sw material_${t}_valid4 material) $RO --tasks $t --union $UNION4 --min-hard 4 --final-readouts R3 \
       --out-root $V2R/valid4 --log $V2R/valid4/readout_log_material_${t}_$r.txt || exit 1
done
touch $ST/sf_${r}.done; log "ALL DONE"
