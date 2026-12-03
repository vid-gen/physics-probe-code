#!/bin/bash
set -uo pipefail
T6=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
Q=$(dirname "$T6")/reverse_view_and_material_controls/queue
LIST=${1:-$T6/material_readout/tasks/ALL_material_TASKS.txt}
OUT=$T6/results/genesis_material
[ -s "$LIST" ] || { echo "missing or empty task manifest: $LIST" >&2; exit 2; }
mkdir -p "$OUT"
failed=()
while true; do
    left=0
    failed=()
    while IFS= read -r task; do
        [ -z "$task" ] && continue
        [ "$task" = 9_material_zfinish ] && continue
        [[ "$task" == *material* && "$task" != *GENSIM* ]] || { echo "invalid task in manifest: $task" >&2; exit 2; }
        if [ -e "$Q/done/$task.sh" ]; then
            :
        elif [ -e "$Q/failed/$task.sh" ] || [ -e "$Q/cancelled/$task.sh" ]; then
            failed+=("$task")
        else
            left=$((left+1))
        fi
    done < "$LIST"
    [ "$left" -eq 0 ] && break
    sleep 180
done
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
source ~/miniforge3/etc/profile.d/conda.sh
conda activate diffusion_encoder
python -I "$T6/material_readout/readout/m_baselines.py"; baseline_rc=$?
python -I "$T6/material_readout/readout/m_summary.py"; summary_rc=$?
if [ "${#failed[@]}" -gt 0 ] || [ "$baseline_rc" -ne 0 ] || [ "$summary_rc" -ne 0 ]; then
    { printf 'baselines_rc=%s summary_rc=%s\n' "$baseline_rc" "$summary_rc"; printf '%s\n' "${failed[@]}"; } > "$OUT/MAT_SOME_FAILED"
else
    rm -f "$OUT/MAT_SOME_FAILED"
fi
{ date '+finished %F %T'; printf 'baselines_rc=%s summary_rc=%s failed_tasks=%s\n' "$baseline_rc" "$summary_rc" "${#failed[@]}"; } > "$OUT/MAT_FINISHED"
[ "$baseline_rc" -eq 0 ] && [ "$summary_rc" -eq 0 ]
