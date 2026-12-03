#!/bin/bash
set -euo pipefail
T4=${OUTPUT_ROOT}/temporal_and_shape_controls
O=$1; N=$2; G=$3; H=$4; X=$5; CMD=$6
for d in pending running done; do [ -e $T4/queue/$d/$N.sh ] && { echo "exists in $d: $N"; exit 0; }; done
tmp=$T4/queue/tmp/$N.sh
{ echo '#!/bin/bash'; echo "# GPU_MEM_GB=$G"; echo "# HOST_MEM_GB=$H"; echo "# OWNER=$O"; [ -n "$X" ] && printf '%s\n' "$X"; echo 'set -uo pipefail'; echo "$CMD"; } > $tmp
chmod +x $tmp; mv $tmp $T4/queue/pending/$N.sh; echo "queued $N"
