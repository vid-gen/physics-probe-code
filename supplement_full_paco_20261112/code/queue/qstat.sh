#!/bin/bash
D=${OUTPUT_ROOT}/queue
c(){ ls $D/$1/*.sh 2>/dev/null | wc -l; }
echo "pending=$(c pending) running=$(c running) done=$(c done) failed=$(c failed) HOLD=$([ -f $D/HOLD ] && echo yes || echo no) STALL=$([ -f $D/STALL_ALERT ] && echo YES || echo no)"
for f in $D/state/*.json; do [ -e "$f" ] || continue; case $(basename $f) in runner_*) continue;; esac
  python3 -c "import json,sys,time;d=json.load(open(sys.argv[1]));print('  RUN',sys.argv[1].rsplit('/',1)[1][:-5],'cards',d['cards'],'on',d['key'],'%.0fmin'%((time.time()-d['start_ts'])/60))" $f; done
for f in $D/state/runner_*.json; do [ -e "$f" ] || continue
  python3 -c "import json,sys,time;d=json.load(open(sys.argv[1]));print('  RUNNER',d['key'],'exited' if d.get('exited') else 'alive','hb %.0fs ago'%(time.time()-d['ts']),'running',len(d['running']))" $f; done
ls $D/failed/*.reason 2>/dev/null | head -20 | while read r; do echo "  FAILED $(basename $r .reason): $(head -c 160 $r)"; done
[ -f $D/STALL_ALERT ] && head -5 $D/STALL_ALERT
