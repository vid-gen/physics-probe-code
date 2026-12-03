"""(Original non-English docstring omitted in the public release.)"""
import argparse
from common import *

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
    lock=verify_sources();selected=[r for r in rows() if not a.smoke or r['group_index'] in [0,1]]
    if time.time()>=DEADLINE-60:status('paused_deadline_before_generation');raise SystemExit(3)
    generator=source_module('generate')
    import genesis as gs
    gs.init(backend=gs.gpu,precision='32',logging_level='warning',seed=2026091871)
    start=time.time()
    for i,r in enumerate(selected):
        if time.time()>=DEADLINE-30:status('paused_deadline',completed=i,total=len(selected));raise SystemExit(3)
        generator.generate_one(gs,r)
        if i%4==3:
            status('generating',done=i+1,total=len(selected),seconds=time.time()-start)
            print(json.dumps(dict(generated=i+1,total=len(selected),seconds=time.time()-start)),flush=True)
    status('smoke_generated_pending_audit' if a.smoke else 'all_generated_pending_audit',videos=len(selected))

if __name__=='__main__':main()
