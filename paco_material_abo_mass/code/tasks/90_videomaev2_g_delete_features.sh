#!/bin/bash
set -uo pipefail
: "${OUTPUT_ROOT:?set OUTPUT_ROOT to an absolute output directory}"
case "$OUTPUT_ROOT" in /*) ;; *) echo 'refuse: OUTPUT_ROOT must be absolute'; exit 8;; esac
OUTPUT_ROOT=$(realpath -e -- "$OUTPUT_ROOT") || exit 8
[ -d "$OUTPUT_ROOT" ] && [ "$OUTPUT_ROOT" != / ] || { echo 'refuse: invalid OUTPUT_ROOT'; exit 8; }
FEATURE_DIR="$OUTPUT_ROOT/features/videomaev2_g"
RESULT_DIR="$OUTPUT_ROOT/results/paco_full_videomaev2_g"
resolved=$(realpath -m -- "$FEATURE_DIR") || exit 8
[ "$resolved" = "$FEATURE_DIR" ] || { echo 'refuse: feature path resolves elsewhere'; exit 8; }
python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if d["PASS"] else 7)' "$RESULT_DIR/ACCEPT_AUTO.json" || { echo 'ACCEPT_AUTO not PASS -> keep features'; exit 7; }
du -sh -- "$FEATURE_DIR"; rm -rf -- "$FEATURE_DIR" && echo "deleted $FEATURE_DIR $(date '+%F %T')" | tee -a "$RESULT_DIR/features_deleted.txt"
