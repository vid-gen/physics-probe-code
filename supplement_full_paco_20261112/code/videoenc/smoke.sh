#!/bin/bash
set -uo pipefail
M=${1:?set model to videomaev2_g or videoprism_l}
case "$M" in videomaev2_g|videoprism_l) ;; *) echo 'refuse: unknown smoke model'; exit 8;; esac
: "${OUTPUT_ROOT:?set OUTPUT_ROOT to an absolute output directory}"
case "$OUTPUT_ROOT" in /*) ;; *) echo 'refuse: OUTPUT_ROOT must be absolute'; exit 8;; esac
OUTPUT_ROOT=$(realpath -e -- "$OUTPUT_ROOT") || exit 8
[ -d "$OUTPUT_ROOT" ] && [ "$OUTPUT_ROOT" != / ] || { echo 'refuse: invalid OUTPUT_ROOT'; exit 8; }
ROOT=${DATA_ROOT}; D=${OUTPUT_ROOT}; V=$D/videoenc; VC=${SUPP_CODE}/videoenc
S=$V/checks/smoke/$M
resolved=$(realpath -m -- "$S") || exit 8
[ "$resolved" = "$S" ] || { echo 'refuse: smoke path resolves elsewhere'; exit 8; }
rm -rf -- "$S"; mkdir -p -- "$S"
export VE_SMOKE_IMAGE_IDS=$(head -1 "$V/checks/smoke_images.txt") OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0
exec 9>"$D/locks/local_gpu.lock"
echo "waiting lock $(date +%T)"; flock -w 1800 9 || { echo "lock timeout"; exit 9; }; echo "got lock $(date +%T)"
C=${PROBE_REPO}
case $M in videomaev2_g) ENV=vjepa_probe; EX="";; videoprism_l) ENV=videoprism_jax; EX=${PYOVERLAY_VP:+:$PYOVERLAY_VP}; export XLA_PYTHON_CLIENT_MEM_FRACTION=0.12;; esac
( source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}" && conda activate "$ENV" && cd "$V/wd" && \
  PYTHONDONTWRITEBYTECODE=1 MASS_PROBE_ROOT=$ROOT HF_HUB_OFFLINE=1 HF_HOME=${MODEL_ROOT} PYTHONPATH=$C/v2f_models:$C/src$EX \
  python "$VC/extract_fb.py" --fallback none --model "venc_v2f:$M" --task paco_material --out-root "$S/none" --num-workers 4 --progress-every 50 ) > "$S/none.log" 2>&1
echo "none rc=$? $(date +%T)"
bash "$VC/run_extract.sh" "$M" "$S/feat" > "$S/dual.log" 2>&1; echo "dual rc=$? $(date +%T)"
flock -u 9; echo "released lock $(date +%T)"
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}" && conda activate diffusion_encoder && cd "$V/wd" && python "$VC/smoke_compare.py" "$S" "$M" > "$S/compare.json"; echo "compare rc=$?"
head -c 1500 "$S/compare.json"
