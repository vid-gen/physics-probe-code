#!/bin/bash
set -eo pipefail
source ~/miniforge3/etc/profile.d/conda.sh && conda activate cosmos_probe
cd ${DATA_ROOT}/reverse_view_and_material_controls/reverse_viewpoint/extract
export V_WIN=w33 V_VIEW=elev15 V_TASKS=mass,friction,kinematics; ${DATA_ROOT}/reverse_view_and_material_controls/bin/memwatch.sh cosmos-elev15-e0 python -I extract_cosmos_V.py --model cosmos25_2b --group e0 --modes ordered --sigmas selected
