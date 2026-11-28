#!/bin/bash
D=${DATA_ROOT:?set DATA_ROOT}/physionpp
mkdir -p $D/raw $D/logs
cd $D/raw || exit 1
rm -f $D/logs/download.DONE $D/logs/download.FAILED
ok=1
for f in readout_data.zip test_data.zip human_data.zip; do
  for try in 1 2 3 4 5; do
    curl -sS -L -C - --retry 5 --retry-delay 10 -o $f https://physion-v2.s3.amazonaws.com/$f && break
    sleep 20
  done
  exp=$(curl -sSI https://physion-v2.s3.amazonaws.com/$f | grep -i content-length | awk '{print $2}' | tr -d '\r')
  got=$(stat -c %s $f)
  echo "$f expected=$exp got=$got"
  [ "$exp" = "$got" ] || ok=0
done
if [ $ok = 1 ]; then touch $D/logs/download.DONE; else touch $D/logs/download.FAILED; fi
