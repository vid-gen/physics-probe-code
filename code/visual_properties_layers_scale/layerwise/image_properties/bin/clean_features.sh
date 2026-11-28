#!/bin/bash
set -uo pipefail
T2=${OUTPUT_ROOT}/paper_runs_20261106_layerwise
FEAT=$(realpath -e $T2/features) || exit 2
REL=$1; shift
case "$REL" in /*|*..*|"") echo "refuse: bad relative path '$REL'"; exit 2;; esac
TGT=$(realpath -e "$FEAT/$REL" 2>/dev/null) || { echo "target missing: $FEAT/$REL (already deleted?)"; echo "$(date '+%F %T')	SKIP_MISSING	$FEAT/$REL	-	${HOSTNAME}" >> $T2/deletion_log.txt; exit 0; }
case "$TGT" in "$FEAT"/?*) ;; *) echo "refuse: $TGT not inside $FEAT"; exit 2;; esac
[ -d "$TGT" ] || { echo "refuse: not a directory $TGT"; exit 2; }
for m in "$@"; do [ -e "$m" ] || { echo "marker missing: $m -> nothing deleted"; exit 3; }; done
if find "$TGT" -type f \( -name '*.safetensors' -o -name '*.pth' -o -name '*.ckpt' -o -name '*.bin' \) | grep -q .; then
  echo "refuse: weight-like files under $TGT"; exit 2; fi
if find "$TGT" -type l | grep -q .; then echo "refuse: symlinks under $TGT"; exit 2; fi
SZ=$(du -sb "$TGT" | cut -f1); NF=$(find "$TGT" -type f | wc -l)
rm -rf --one-file-system "$TGT"; rc=$?
echo "$(date '+%F %T')	DELETED rc=$rc	$TGT	bytes=$SZ files=$NF	markers=$*	${HOSTNAME}" >> $T2/deletion_log.txt
echo "deleted $TGT ($SZ bytes, $NF files) rc=$rc"
exit $rc
