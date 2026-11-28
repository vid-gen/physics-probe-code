"""CPU tests: mask-token geometry + pooling with the fake encoder (incl. VideoPrism-style padding, tubelet 1/2, patch 14).
Run: OMP_NUM_THREADS=4 python tests/test_extract.py"""
import sys, tempfile, json, os
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import extract_physionpp as ex
from fake_venc import load_encoder

def synth(T=32):
    fr = np.full((T, 384, 384, 3), 50, np.uint8)
    mk = np.zeros((T, 256, 256), bool)
    for t in range(T):
        y0 = 40 + 3 * t
        mk[t, y0:y0 + 64, 100:164] = True
        fr[t, int(y0 * 1.5):int((y0 + 64) * 1.5), 150:246, 0] = 250
    mk[5:7] = False; fr[5:7, :, :, 0] = 50
    return fr, mk

ok = True
for ck in ['fake_p16_t2', 'fake_p18_t1_pad', 'fake_p14_t2']:
    enc = load_encoder(ck)
    geo = enc.geometry(384); T = enc.t_out(32); tb = enc.static['tubelet']
    fr, mk = synth()
    w = ex.mask_token_weights(mk, geo, T, tb if T != 32 else 1, 'cpu')
    assert w.shape == (T, *geo['grid']), (w.shape, geo)
    G = torch.empty((enc.static['n_layers'], T, 4)); M = torch.empty_like(G)
    def on_layer(i, z):
        g, m = ex.pool_layer(z, w); G[i], M[i] = g, m
    enc.forward_layers(fr, input_res=384, on_layer=on_layer)
    red_in = M[0, :, 0][w.sum((1, 2)) > 0]
    red_glob = G[0, :, 0]
    zero_slices = (w.sum((1, 2)) == 0).nonzero().flatten().tolist()
    x01 = enc.prepare(fr, geo); p = enc.static['patch']
    r = torch.nn.functional.avg_pool2d(x01[:, :1], p)[:, 0]; r = r.reshape(T, -1, *r.shape[1:]).mean(1)
    ref = (r * w).sum((1, 2)) / w.sum((1, 2)).clamp_min(1e-12)
    err = float((M[0, :, 0] - ref * (w.sum((1, 2)) > 0)).abs().max())
    print(ck, 'geo', geo['encoded'], geo['pad'], geo['grid'], 'T', T, 'masked red min/mean', round(float(red_in.min()), 3), round(float(red_in.mean()), 3),
          'global red mean', round(float(red_glob.mean()), 3), 'zero slices', zero_slices, 'max err vs ref (bf16 tokens)', round(err, 4))
    ok &= red_in.mean() > 0.75 and red_glob.mean() < 0.4 and err < 0.02 and (len(zero_slices) >= 1) == (tb == 1)
    ok &= torch.allclose(G[1] - G[0], torch.ones_like(G[0]), atol=0.02)

with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
    rc = ex.main(['--ckpt', 'fake_p16_t2', '--fake', '--uids',
                  'mass_collision_pp__mass_collision-target=cone-zdloc=1__0000,bouncy_platform_pp-copy0__bouncy_platform-use_blocker_with_hole=0-target=bowl__0000',
                  '--device', 'cpu', '--out', td])
    files = sorted(Path(td).rglob('*.npz'))
    z = np.load(files[0]); print('e2e rc', rc, 'files', len(files), {k: z[k].shape for k in z.files if k != 'meta_json'}, 'mask_w', z['mask_w'].round(1)[:8])
    rc2 = ex.main(['--ckpt', 'fake_p16_t2', '--fake', '--uids', 'mass_collision_pp__mass_collision-target=cone-zdloc=1__0000', '--device', 'cpu', '--out', td])
    ok &= rc == 0 and rc2 == 0 and len(files) == 2
print('ALL OK' if ok else 'FAILED')
sys.exit(0 if ok else 1)
