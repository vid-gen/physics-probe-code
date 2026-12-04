#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 ]]; then
  echo 'Usage: bash reproduce.sh prepare|render|audit /absolute/new_output_directory' >&2
  exit 2
fi
mode=$1
out=$2
[[ "$out" = /* ]] || { echo 'Output directory must be absolute.' >&2; exit 2; }
protocol=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
package=$(cd -- "$protocol/.." && pwd)
code="$protocol/code"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 LP_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
case "$mode" in
  prepare)
    mkdir -p -- "$out"
    python "$code/build_plan_material.py" \
      --groups-a 48 --groups-b 48 --seed 20261109 \
      --selection "$protocol/selection.json" \
      --texture-root "$out/inputs/textures" --asset-root "$out/inputs/assets" \
      --output "$out/plan_material.json"
    python - "$package/02_labels_and_splits/plan_material.json" "$out/plan_material.json" <<'PY'
import copy, json, sys
from pathlib import Path
old, new = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
assert len(old) == len(new) == 864, 'Unexpected simulation count'
path_fields = ('texture_file', 'visual_mesh_file', 'normal_texture_file', 'metallic_roughness_texture_file')
def normalized(rows):
    rows = copy.deepcopy(rows)
    for row in rows:
        for field in path_fields:
            if row.get(field):
                row[field] = Path(row[field]).name
    return rows
assert normalized(old) == normalized(new), 'Rebuilt plan differs beyond asset directory paths'
print('Rebuilt plan matches archived plan, apart from asset directories.')
PY
    ;;
  render)
    [[ "$(hostname -s)" = "${RUN_NODE:-$(hostname -s)}" ]] || { echo 'This archived generator requires <node> with working NVIDIA EGL.' >&2; exit 1; }
    : "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to an allocated GPU before rendering}"
    export PYOPENGL_PLATFORM=egl
    export XDG_CACHE_HOME="$out/cache/xdg" NUMBA_CACHE_DIR="$out/cache/numba"
    export TAICHI_REPO_DIR="$out/cache/taichi" MPLCONFIGDIR="$out/cache/matplotlib"
    python "$code/gen_material.py" --plan "$out/plan_material.json" \
      --data "$out/01_data" --assets-root "$out/inputs" --shard 0/1
    ;;
  audit)
    python "$code/audit_material.py" --all --mass-atol 0 --plan "$out/plan_material.json" \
      --data "$out/01_data" --out "$out/04_index_and_audit"
    cp -- "$out/04_index_and_audit/trial_audit_summary.json" "$out/04_index_and_audit/audit.json"
    cp -- "$out/04_index_and_audit/trial_audit.jsonl" "$out/04_index_and_audit/sample_audit.jsonl"
    ;;
  *) echo 'Mode must be prepare, render or audit.' >&2; exit 2 ;;
esac
