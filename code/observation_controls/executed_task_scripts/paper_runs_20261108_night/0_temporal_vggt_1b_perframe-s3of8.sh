#!/bin/bash
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate diffusion_encoder
cd ${DATA_ROOT}/paper_runs_20261108_night/temporal_controls/extract
${DATA_ROOT}/paper_runs_20261108_night/bin/memwatch.sh pf-vggt-s3 python -I perframe.py --model vggt_1b --shard 3/8
