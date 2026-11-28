import sys, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, torch
import core as C
import native_core as NC
torch.set_num_threads(4)
rows = C.label_rows('friction'); sha = C.manifest_sha()
t0 = time.time(); enc, pred = C.load_student(); print('load', round(time.time()-t0,1), flush=True)
rgb, mask = C.load_clip('friction', rows[0]['episode_id'], sha[rows[0]['episode_id']])
t0 = time.time(); z = C.encode(enc, rgb); torch.cuda.synchronize(); print('enc', z.shape, z.dtype, round(time.time()-t0,2))
p = C.predict(pred, z); torch.cuda.synchronize()
ref, meta = NC.predict_prefix(enc, pred, rgb, mode='ordered')
print('bitwise vs native_core.predict_prefix:', torch.equal(p.cpu(), ref), float((p.float().cpu()-ref.float()).abs().max()), p.dtype, ref.dtype)
p32 = C.predict(pred, z.float()); print('fp32-z vs bf16-z max diff', float((p32.float()-p.float()).abs().max()))
for B in (1, 4, 8):
    zz = z.expand(B, -1, -1).contiguous().float()
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(3): q = C.predict(pred, zz)
    torch.cuda.synchronize(); dt = (time.time()-t0)/3/B
    print('B', B, 'sec/sample', round(dt,4), 'batch-vs-single maxdiff', float((q[0].float()-p32[0].float()).abs().max()), 'peak GiB', round(torch.cuda.max_memory_allocated()/2**30,2), flush=True)
t0=time.time()
for _ in range(3): z2 = C.encode(enc, rgb)
torch.cuda.synchronize(); print('enc sec', round((time.time()-t0)/3,3), 'deterministic', torch.equal(z2, z))
cov = C.token_coverage(mask[:32]); print('cov sum', cov.sum(), cov.reshape(16,-1).sum(1)[:4])
