#!/bin/bash
set -euo pipefail
T2=${OUTPUT_ROOT}/paper_runs_20261106_layerwise
N=$1; G=$2; H=$3; X=$4; CMD=$5
for d in pending running done; do [ -e $T2/queue/$d/$N.sh ] && { echo "exists in $d: $N"; exit 0; }; done
tmp=$T2/queue/tmp_H/$N.sh
{ echo '#!/bin/bash'; echo "# GPU_MEM_GB=$G"; echo "# HOST_MEM_GB=$H"; echo "# OWNER=H"; [ -n "$X" ] && printf '%s\n' "$X"; echo 'set -uo pipefail'; echo "$CMD"; } > $tmp
chmod +x $tmp; mv $tmp $T2/queue/pending/$N.sh; echo "queued $N"
