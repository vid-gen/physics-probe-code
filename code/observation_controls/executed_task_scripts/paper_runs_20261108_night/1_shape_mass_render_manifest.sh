#!/bin/bash
set -uo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate genesis_sim2
set -e
cd ${DATA_ROOT}/paper_runs_20261108_night/new_shapes/gen
python build_manifest_mass_shape.py --plan plan_mass_shape.json --sub ${DATA_ROOT}/genesis_new_shapes_pack/05_mass_batch_supplement
python preview_audit.py ${DATA_ROOT}/genesis_new_shapes_pack/05_mass_batch_supplement/01_data ${DATA_ROOT}/paper_runs_20261108_night/new_shapes/gen/preview_all > ${DATA_ROOT}/paper_runs_20261108_night/new_shapes/gen/preview_all.jsonl
wc -l ${DATA_ROOT}/paper_runs_20261108_night/new_shapes/gen/preview_all.jsonl
