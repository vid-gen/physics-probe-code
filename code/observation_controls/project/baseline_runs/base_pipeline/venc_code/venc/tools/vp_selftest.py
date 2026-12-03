"""VideoPrism capture parity (videoprism_jax env). python tools/vp_selftest.py <videoprism_b|videoprism_l>
  * embeddings from the capturing scan == untouched official model.apply (bitwise), bf16
  * temporal_ln(last temporal layer) == official embeddings; spatial_ln(last spatial layer) == official spatial_features
  * dtype / dlpack path of the returned grids
writes align/selftest_vp_<ckpt>.json
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
VENC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VENC.parent))
import numpy as np
import torch


def main():
    ck = sys.argv[1]
    from venc import load_encoder
    from venc import videoprism_jax as vpj
    import jax
    import jax.numpy as jnp
    e = load_encoder(ck, 'cuda')
    f = sorted(Path(os.path.join(os.environ.get('DATA_ROOT', '.'), 'ssv2_collision_probe/data/frames32')).glob('*.npy'))[0]
    x = np.ascontiguousarray(np.load(f)[:32])
    geo = e.geometry(None)
    x01 = e.prepare(x, geo)
    emb_c, inter = e.run_official(x01, capture=True)
    emb_o = e.run_official(x01, capture=False)[0]
    res = dict(ckpt=ck, geometry=geo, emb_bitwise_equal=bool(jnp.array_equal(emb_c, emb_o)),
               emb_dtype=str(emb_c.dtype))
    sp = inter['spatial_encoder']['transformers_stack']['Repeat_0']['layer_outputs'][0]
    tp = inter['temporal_encoder']['transformers_stack']['Repeat_0']['layer_outputs'][0]
    res['layer_dtype'] = str(sp.dtype)
    res['spatial_shape'], res['temporal_shape'] = list(sp.shape), list(tp.shape)
    xx = jax.device_put(jnp.asarray(x01.permute(0, 2, 3, 1)[None].float().cpu().numpy()), e.jdev)
    vpj._PATCHED['enabled'] = False
    _, outs = jax.jit(lambda s, v: e.model.apply(s, v, train=False, return_intermediate=['spatial_features']))(e.state, xx)
    vpj._PATCHED['enabled'] = True
    from videoprism import layers
    ln_p = e.state['params']['spatial_ln']
    ln = layers.LayerNorm(name='spatial_ln', fprop_dtype=e.model.fprop_dtype)
    sp_ln = ln.apply({'params': ln_p}, sp[-1])
    t, n, d = sp.shape[1:]
    off = outs['spatial_features'].reshape(t, n, d)
    res['spatial_ln_of_last_layer_max_abs_vs_official'] = float(jnp.abs(sp_ln.astype(jnp.float32) - off.astype(jnp.float32)).max())
    tln = layers.LayerNorm(name='temporal_ln', fprop_dtype=e.model.fprop_dtype)
    tp_ln = tln.apply({'params': e.state['params']['temporal_ln']}, tp[-1])
    emb_r = jnp.transpose(tp_ln, (1, 0, 2)).reshape(1, t * n, d)
    res['temporal_ln_of_last_layer_max_abs_vs_embeddings'] = float(jnp.abs(emb_r.astype(jnp.float32) - emb_o.astype(jnp.float32)).max())
    g = e.forward_layers(x)
    res['grid_dtype'], res['grid_device'], res['n_layers'] = str(g[0].dtype), str(g[0].device), len(g)
    try:
        torch.from_dlpack(sp[0])
        res['dlpack'] = True
    except Exception as ex:
        res['dlpack'] = repr(ex)[:200]
    out = VENC / 'align' / f'selftest_vp_{ck}.json'
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == '__main__':
    main()
