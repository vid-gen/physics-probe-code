#!/usr/bin/env bash
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export VPLS_CODE="${VPLS_CODE:-$_here}"
export PROBE_REPO="${PROBE_REPO:-$VPLS_CODE/probe_repo}"
: "${DATA_ROOT:?set DATA_ROOT}" "${MODEL_ROOT:?set MODEL_ROOT}" "${OUTPUT_ROOT:?set OUTPUT_ROOT}"
export DATA_ROOT MODEL_ROOT OUTPUT_ROOT
export MASS_PROBE_ROOT="${MASS_PROBE_ROOT:-$DATA_ROOT}"
export HF_HOME="${HF_HOME:-$MODEL_ROOT}" HF_HUB_OFFLINE=1
export CANON_ROOT="${CANON_ROOT:-$VPLS_CODE/../../manifests/visual_properties_layers_scale/canon}"
export GENESIS_CODE="${GENESIS_CODE:-$VPLS_CODE/../genesis_states_dynamics}"
export VGGT_SRC="${VGGT_SRC:-$DATA_ROOT/third_party/vggt_a288dd0}"
export VDA_REPO="${VDA_REPO:-$DATA_ROOT/third_party/Video-Depth-Anything}"
export PYOVERLAY_VP="${PYOVERLAY_VP:-}"
export CONDA_SH="${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
export CONDA_ENVS="${CONDA_ENVS:-$HOME/miniforge3/envs}"
mkdir -p "$OUTPUT_ROOT"
