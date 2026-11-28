export ROOT=${DATA_ROOT}
export GEN_RUN=${OUTPUT_ROOT}/generative_sf
export C=${PROBE_REPO}
export GEN_PREV1=${DATA_ROOT}/release_generative_models/runs/W1
export GEN_PREV3=${DATA_ROOT}/release_generative_models/runs/W3
export HEADS=${OUTPUT_ROOT}/generative_sf/heads
export MASS_PROBE_ROOT=$ROOT HF_HOME=${MODEL_ROOT} HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export PYTHONPATH=${PROBE_REPO}/scripts/v2_fair_drivers/generative:$C/src
source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
export PYTHONNOUSERSITE=1
