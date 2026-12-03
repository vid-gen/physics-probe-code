#!/bin/bash
set -uo pipefail
M=$1; FEAT=$2; shift 2
ROOT=${DATA_ROOT}
C=${PROBE_REPO}
VC=${SUPP_CODE}/videoenc
V=${OUTPUT_ROOT}/videoenc
case $M in
  videomaev2_g) ENV=vjepa_probe; EXTRA=""; unset XLA_PYTHON_CLIENT_MEM_FRACTION || true;;
  videoprism_l) ENV=videoprism_jax; EXTRA=${PYOVERLAY_VP:-}; export XLA_PYTHON_CLIENT_MEM_FRACTION=0.12;;
  *) echo "unknown model $M"; exit 2;;
esac
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}" && conda activate $ENV
T=${OMP_NUM_THREADS:-4}; [ "$T" -gt 6 ] && T=6
export OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T
export PYTHONDONTWRITEBYTECODE=1 MASS_PROBE_ROOT=$ROOT HF_HUB_OFFLINE=1 HF_HOME=${MODEL_ROOT} \
       HF_TOKEN_PATH=$HOME/.cache/huggingface/token PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=$VC/models:$C/v2f_models:$C/src${EXTRA:+:$EXTRA}
mkdir -p $V/wd && cd $V/wd
echo "[run_extract] model=$M env=$ENV feat=$FEAT args=$* host=$(hostname) CVD=${CUDA_VISIBLE_DEVICES:-} OMP=$OMP_NUM_THREADS $(date '+%F %T')"
if [ -f $FEAT/split_report.json ] && [ ! -d $FEAT/dual ]; then
  echo "[run_extract] already split -> skip"; exit 0
fi
python $VC/extract_fb.py --fallback max_cover --model venc_all_v2f:$M --task paco_material --out-root $FEAT/dual \
  --num-workers 4 --progress-every 50 "$@"; rc=$?
echo "[run_extract] extract rc=$rc $(date '+%F %T')"; [ $rc -eq 0 ] || exit $rc
conda activate diffusion_encoder; export PYTHONPATH=$C/src
case $M in videomaev2_g) CAND=L10,L20,L30,L40;; videoprism_l) CAND=L07,L14,L21,L28;; esac
python $VC/split_dual.py --feat $FEAT --model $M --cand $CAND --delete-dual; rc=$?
echo "[run_extract] split rc=$rc $(date '+%F %T')"; exit $rc
