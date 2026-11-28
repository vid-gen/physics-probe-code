source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
conda activate diffusion_encoder
export ROOT=${DATA_ROOT}
export C=${PROBE_REPO}
export R=${OUTPUT_ROOT}/release_image_encoders
export M=$R/material_mlp
export MASS_PROBE_ROOT=$ROOT
export PYTHONPATH=$C/src
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export FEAT=$M/features/v2_fair
export MS=${VPLS_CODE:?source code/visual_properties_layers_scale/env.sh first}/material_mlp_lastlayer
