#!/usr/bin/env bash
_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SUPP_CODE="${SUPP_CODE:-$_here}"
export PROBE_REPO="${PROBE_REPO:-$SUPP_CODE/shared}"
: "${DATA_ROOT:?set DATA_ROOT}" "${MODEL_ROOT:?set MODEL_ROOT}" "${OUTPUT_ROOT:?set OUTPUT_ROOT}"
export DATA_ROOT MODEL_ROOT OUTPUT_ROOT
export MASS_PROBE_ROOT="${MASS_PROBE_ROOT:-$DATA_ROOT}"
export HF_HOME="${HF_HOME:-$MODEL_ROOT}" HF_HUB_OFFLINE=1
export MATERIAL_MASK_DIR="${MATERIAL_MASK_DIR:-$_here/../../code/visual_properties_layers_scale/probe_repo/data/manifests}"
export CANON_ROOT="${CANON_ROOT:-$SUPP_CODE/../manifests/canon}"
export CONDA_SH="${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}"
mkdir -p "$OUTPUT_ROOT"
