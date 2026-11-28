#!/bin/bash
T=${OUTPUT_ROOT}/paper_runs_20261105
NAME=$1; G=$2; H=$3; shift 3
tmp=$T/A/tasks_staged/$NAME.sh
{ echo "#!/bin/bash"; echo "# GPU_MEM_GB=$G"; echo "# HOST_MEM_GB=$H"; echo "# OWNER=A"; [ -n "${AFTER:-}" ] && echo "# AFTER=$AFTER"; [ -n "${AFTER_TASK:-}" ] && echo "# AFTER_TASK=$AFTER_TASK"; echo "set -uo pipefail"; echo "$*"; } > $tmp
if [ -e $T/queue/pending/$NAME.sh ] || [ -e $T/queue/running/$NAME.sh ] || [ -e $T/queue/done/$NAME.sh ]; then echo "exists: $NAME"; exit 1; fi
cp $tmp $T/queue/pending/.$NAME.tmp && mv $T/queue/pending/.$NAME.tmp $T/queue/pending/$NAME.sh && echo "queued $NAME"
