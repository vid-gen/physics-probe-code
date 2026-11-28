"""Native-predictor interventions, step 1 (one queue task per scene): context tokens + baseline native-predictor outputs, then fixed readouts,
then enqueue the edit tasks of this scene.

  python extract.py --scene friction|rotation [--limit N] [--no-enqueue]

Per episode -> FEAT/<scene>/<episode_id>.pt : z (9216,1024) fp32 encoder output (exact predictor input),
  cov_ctx (9216,) / cov_fut (9216,) object coverage per token (context frames 1-32 / future frames 33-64; the future
  coverage is only a diagnostic, never used by a readout), pooled baseline predictor features (PRED_POOLS) and pooled
  context features (CTX_POOLS), sha of the predicted tokens.
Then heads (heads.fit_all) and enqueue edit tasks (make_tasks.enqueue).
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np

import core as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene', required=True, choices=list(C.SCENES))
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--no-enqueue', action='store_true')
    args = ap.parse_args()
    import torch
    torch.set_num_threads(4)
    rows = C.label_rows(args.scene)
    sha = C.manifest_sha(args.scene)
    out = C.FEAT / args.scene
    out.mkdir(parents=True, exist_ok=True)
    todo = [r for r in rows if not (out / f"{r['episode_id']}.pt").exists()]
    if args.limit:
        todo = todo[:args.limit]
    t0 = time.time()
    if todo:
        enc, pred = C.load_student()
        import native_core as NC
        for i, r in enumerate(todo):
            eid = r['episode_id']
            rgb, mask = C.load_clip(C.SCENES[args.scene]['task'], eid, sha[eid], C.SCENES[args.scene].get('data'))
            z = C.encode(enc, rgb)
            p = C.predict(pred, z)
            if i == 0:
                ref, _ = NC.predict_prefix(enc, pred, rgb, mode='ordered')
                assert torch.equal(p.cpu(), ref), 'predict path differs from native_core'
            cov_ctx = torch.from_numpy(C.token_coverage(mask[:32]))
            cov_fut = torch.from_numpy(C.token_coverage(mask[32:]))
            dev = z.device
            last = cov_ctx.reshape(C.TT, -1)[-1][None].to(dev)
            pp = {k: v[0].cpu() for k, v in C.pool_pred(p, last).items()}
            pc = {k: v[0].cpu() for k, v in C.pool_ctx(z, cov_ctx[None].to(dev)).items()}
            rec = dict(episode_id=eid, z=z[0].cpu().clone(), cov_ctx=cov_ctx, cov_fut=cov_fut, pred_pool=pp, ctx_pool=pc,
                       pred_sha=hashlib.sha256(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest(),
                       clip='video frames 1..64; context 1..32; future 33..64')
            tmp = out / f'{eid}.pt.tmp'
            torch.save(rec, tmp)
            tmp.replace(out / f'{eid}.pt')
            if i % 16 == 0:
                print(f'{i + 1}/{len(todo)} {time.time() - t0:.0f}s peak {torch.cuda.max_memory_allocated() / 2**30:.2f}GiB', flush=True)
        del enc, pred
        torch.cuda.empty_cache()
    missing = [r['episode_id'] for r in rows if not (out / f"{r['episode_id']}.pt").exists()]
    if missing:
        print('partial extraction, missing', len(missing))
        return
    (out / 'COMPLETE').write_text(time.strftime('%F %T') + f' n={len(rows)}\n')
    import heads
    heads.fit_all(args.scene)
    if not args.no_enqueue:
        import make_tasks
        make_tasks.enqueue(args.scene)


if __name__ == '__main__':
    main()
