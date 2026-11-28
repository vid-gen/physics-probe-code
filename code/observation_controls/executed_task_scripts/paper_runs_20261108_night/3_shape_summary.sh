#!/bin/bash
set -uo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate vjepa_probe
cd ${DATA_ROOT}/paper_runs_20261108_night/new_shapes/readout
python -I summary_shape_q.py
