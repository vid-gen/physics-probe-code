#!/usr/bin/env bash
#SBATCH --job-name=rel_fp_replay3
#SBATCH --partition=batch
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=22
#SBATCH --mem=220G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out
set -uo pipefail
: "${SUPP_ROOT:?set SUPP_ROOT to the supplement directory}"
source "$SUPP_ROOT/code/env.sh"
export VE_SMOKE_IMAGE_IDS="${VE_SMOKE_IMAGE_IDS:-68212,73973,120388,14044,16823,89,2296,306798,550702,507939,365819,231822}"
FEAT=$OUTPUT_ROOT/replay_level3/features/videomaev2_g
rm -rf "$FEAT"; mkdir -p "$FEAT" "$OUTPUT_ROOT/videoenc/wd"
echo "host=$(hostname) start=$(date '+%F %T') images=$VE_SMOKE_IMAGE_IDS"
bash "$SUPP_CODE/videoenc/run_extract.sh" videomaev2_g "$FEAT"; rc=$?
echo "extract rc=$rc $(date '+%F %T')"; [ $rc -eq 0 ] || exit $rc
source "$CONDA_SH" && conda activate diffusion_encoder
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python "$SUPP_ROOT/replay/replay_level3_compare.py" --store "$FEAT/fbmax4/paco_material/videomaev2_g"; rc=$?
echo "compare rc=$rc end=$(date '+%F %T')"; exit $rc
