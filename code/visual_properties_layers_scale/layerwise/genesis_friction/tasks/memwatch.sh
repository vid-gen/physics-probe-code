#!/bin/bash
tag=$1; shift
/usr/bin/time -f "[memwatch] $tag maxrss_kB=%M wall=%e" "$@" &
pid=$!
peak=0
while kill -0 $pid 2>/dev/null; do
  pids=$(pstree -p $pid 2>/dev/null | grep -o '([0-9]\+)' | tr -d '()' | paste -sd'|')
  if [ -n "$pids" ]; then
    m=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', *' -v p="^(${pids})$" '$1~p{s+=$2} END{print s+0}')
    [ "${m:-0}" -gt "$peak" ] && peak=$m
  fi
  sleep 3
done
wait $pid; rc=$?
echo "[memwatch] $tag gpu_peak_MiB=$peak rc=$rc"
exit $rc
