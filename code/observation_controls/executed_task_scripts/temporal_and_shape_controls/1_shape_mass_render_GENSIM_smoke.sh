#!/bin/bash
set -uo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate genesis_sim2
cd ${DATA_ROOT}/temporal_and_shape_controls/new_shapes/gen
${DATA_ROOT}/temporal_and_shape_controls/bin/memwatch.sh mass-smoke bash ${DATA_ROOT}/temporal_and_shape_controls/new_shapes/gen/render_on_node.sh python generate_shape.py --plan plan_mass_shape.json --data ${DATA_ROOT}/temporal_and_shape_controls/new_shapes/gen/smoke_data --ids shp_mass_g031_b0_box_camera_a_blue,shp_mass_g031_b0_cylinder_camera_a_blue,shp_mass_g000_b3_box_camera_a_blue,shp_mass_g000_b3_cylinder_camera_a_blue 2>&1 | grep -v 'torch<2.8\|UserWarning\|warn('
python preview_audit.py ${DATA_ROOT}/temporal_and_shape_controls/new_shapes/gen/smoke_data ${DATA_ROOT}/temporal_and_shape_controls/new_shapes/gen/smoke_preview | tee ${DATA_ROOT}/temporal_and_shape_controls/new_shapes/gen/smoke_audit.jsonl
python -c "import json;L=[json.loads(l) for l in open('${DATA_ROOT}/temporal_and_shape_controls/new_shapes/gen/smoke_audit.jsonl')];assert len(L)==4;assert all(x['max_tilt_deg']<0.5 and x['min_margin']>=10 and x['min_mask']>=100 for x in L),L;print('SMOKE_OK')"
