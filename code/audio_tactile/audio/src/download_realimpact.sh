#!/bin/bash
set -u

BASE="http://downloads.cs.stanford.edu/viscam/RealImpact"
DATA="${DATA_ROOT}/RealImpact"
REPO="${OUTPUT_ROOT}/audio_encoder"
PY="${OUTPUT_ROOT}/virtualenvs/audio_encoder/bin/python"
NAMES_FILE="$REPO/data/realimpact_object_names.txt"
LOG="$REPO/outputs/logs/download_realimpact.log"
mkdir -p "$DATA" "$REPO/outputs/logs"

log(){ echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

if [ "$#" -gt 0 ]; then NAMES=("$@"); else mapfile -t NAMES < "$NAMES_FILE"; fi

remote_size(){
  wget -q --spider -S "$BASE/$1.zip" 2>&1 | awk '/[Cc]ontent-[Ll]ength:/{print $2}' | tr -d '\r' | tail -1
}

log "===== RealImpact download START (${#NAMES[@]} objects, delete_zip=${RI_DELETE_ZIP:-0}) ====="
for name in "${NAMES[@]}"; do
  name="$(echo "$name" | tr -d '\r' | xargs)"
  [ -z "$name" ] && continue
  clips="$DATA/wav/$name/_clips.csv"
  if [ -f "$clips" ] && [ "$(( $(wc -l < "$clips") - 1 ))" -ge 1 ]; then
    log ">>> SKIP $name (already exported: $(( $(wc -l < "$clips") - 1 )) clips)"
    continue
  fi
  zip="$DATA/$name.zip"
  log ">>> $name : downloading (wget -c)"
  wget -c --tries=8 --timeout=180 --waitretry=15 -O "$zip" "$BASE/$name.zip" \
       >>"$LOG" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then log "!!! $name wget rc=$rc (will retry next run)"; continue; fi
  rsz="$(remote_size "$name")"; lsz="$(stat -c %s "$zip" 2>/dev/null)"
  if [ -n "$rsz" ] && [ "$rsz" != "$lsz" ]; then
    log "!!! $name incomplete (local=$lsz remote=$rsz); leaving partial for -c resume"
    continue
  fi
  log ">>> $name : zip ok ($lsz bytes) ; exporting subset wav"
  if $PY "$REPO/src/export_realimpact_wav.py" --object "$name" >>"$LOG" 2>&1; then
    log ">>> $name : export done"
    if [ "${RI_DELETE_ZIP:-0}" = "1" ]; then
      rm -f "$zip" && log ">>> $name : deleted zip (RI_DELETE_ZIP=1)"
    fi
  else
    log "!!! $name export failed (zip kept for retry)"
  fi
done
log "===== RealImpact download DONE ====="
touch "$REPO/outputs/PHASE1_REALIMPACT_DOWNLOAD_COMPLETE"
