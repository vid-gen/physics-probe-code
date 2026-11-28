#!/bin/bash
#SBATCH --job-name=level3_vpls
#SBATCH --partition=batch
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=22
#SBATCH --mem=220G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out
set -euo pipefail
HERE="${LEVEL3_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
REL="$(cd "$HERE/../../.." && pwd)"
source "$REL/code/visual_properties_layers_scale/env.sh"
source "${CONDA_SH}" && conda activate diffusion_encoder
export PYTHONPATH="$PROBE_REPO/src" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
OUT="$OUTPUT_ROOT/level3_features"
python "$PROBE_REPO/scripts/v2_fair/00_extract.py" --model dinov3_vitl16 --task mass136 --positions L24 --out-root "$OUT" --num-workers 4
python "$HERE/level3_apply.py" --store "$OUT/mass136/dinov3_vitl16" --release-root "$REL"
