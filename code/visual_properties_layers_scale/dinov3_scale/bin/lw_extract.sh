#!/bin/bash
set -uo pipefail
MODEL=$1; TASKS=$2; shift 2
ROOT=${DATA_ROOT}
C=${PROBE_REPO}
T2=${OUTPUT_ROOT}/temporal_and_shape_controls
case $MODEL in
  dinov3_vits16|dinov3_vitb16|dinov3_vitl16|dinov3_vith16plus|dinov3_vit7b16) ENV=diffusion_encoder;;
  vjepa21_vitl|qwen3vl_8b_vis) ENV=vjepa_probe;;
  ltx25_22b) ENV=ltx25_probe;;
  vggt_1b) ENV=diffusion_encoder; export EXTRA_PYTHONPATH=${VGGT_SRC};;
  cosmos25_2b) ENV=cosmos_probe;;
  *) echo "unknown model $MODEL"; exit 2;;
esac
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}" && conda activate $ENV
export PYTHONDONTWRITEBYTECODE=1 MASS_PROBE_ROOT=$ROOT HF_HUB_OFFLINE=1 HF_HOME=${MODEL_ROOT} \
       HF_TOKEN_PATH=$HOME/.cache/huggingface/token PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=${VPLS_CODE}/dinov3_scale/v2f_models:$C/src:${EXTRA_PYTHONPATH:-}
mkdir -p $T2/R/wd && cd $T2/R/wd
echo "[lw_extract] env=$ENV model=$MODEL tasks=$TASKS args=$* host=$(hostname) CVD=${CUDA_VISIBLE_DEVICES:-} $(date '+%F %T')"
/usr/bin/time -f "[time] maxrss_kb=%M elapsed=%e" python $C/scripts/v2_fair/00_extract.py --model r_v2f:$MODEL --task $TASKS \
   --out-root $T2/features --num-workers 4 --progress-every 50 "$@"; rc=$?
echo "[lw_extract] rc=$rc $(date '+%F %T')"
exit $rc
