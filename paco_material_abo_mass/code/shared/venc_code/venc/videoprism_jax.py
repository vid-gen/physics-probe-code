"""VideoPrism (official JAX/flax google-deepmind/videoprism @0f9f868) adapter; env videoprism_jax only.

Protocol (Genesis physics_videoprism_b_20260930/*/protocol.json): official RGB in [0,1] (no normalisation),
content resized to 384 then zero-padded (RGB01 value 0) 6 px each edge to 396 (patch 18 -> 22x22), fprop bf16,
jax_default_matmul_precision='highest'. Temporal / spatial position tables: the official FactorizedEncoder
interpolates them itself (jax.image.resize bilinear) when T != pos_emb_shape[0] (16 for B, 8 for L) or the patch
grid != 16x16; nothing is changed here.

Layer capture: the official `layers.Repeat.call_with_custom_method` (nn.remat + nn.scan over the stacked
transformer) discards the per-layer outputs (body returns (out, None)). Inside this process only, it is replaced by
an identical scan whose body returns (out, out) and sows the stacked per-layer outputs to 'intermediates'
(the package file is not modified). Parity with the untouched official forward is checked in tools (bitwise).
Layers: spatial_01..spatial_S = spatial transformer block outputs (before spatial_ln), (T, N, D) -> (T, h, w, D);
temporal_01..temporal_4 = temporal block outputs (before temporal_ln), (N, T, D) -> (T, h, w, D). tubelet 1, so
T' = T (64-frame inputs give 64 slices; pool to 32 in the caller if needed).
T == 1: single frame through the same path (official temporal table resized to length 1), 1 slice.
"""
from __future__ import annotations

import os
import time

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')

import numpy as np
import torch

from .common import Encoder

VIDEOPRISM_COMMIT = '0f9f868a8bf433907d065e417f6a17fd736cee5d'
_PATCHED = {}


def _install_capture():
    """Replace Repeat.call_with_custom_method with a capturing twin (same remat/scan configuration)."""
    from flax import linen as nn
    import jax
    from videoprism import layers
    if 'orig' in _PATCHED:
        return
    _PATCHED['orig'] = layers.Repeat.call_with_custom_method

    def call_with_custom_method(self, inputs, *args, main_fn, **kwargs):
        if not _PATCHED.get('enabled', True):
            return _PATCHED['orig'](self, inputs, *args, main_fn=main_fn, **kwargs)

        def body_fn(fn, layer_inputs):
            out = fn(layer_inputs, *args, **kwargs)
            return out, out

        rematted_body_fn = nn.remat(body_fn, prevent_cse=False,
                                    policy=getattr(jax.checkpoint_policies, self.checkpoint_policy, None))
        scan_fn = nn.scan(rematted_body_fn, variable_axes={'params': 0},
                          split_rngs={'params': True, 'dropout': True}, length=self.times)
        outputs, ys = scan_fn(main_fn, inputs)
        self.sow('intermediates', 'layer_outputs', ys)
        return outputs

    layers.Repeat.call_with_custom_method = call_with_custom_method


class VideoPrismEncoder(Encoder):
    def _load(self):
        import jax
        import jax.numpy as jnp
        import videoprism.models as vp
        jax.config.update('jax_default_matmul_precision', 'highest')
        s = self.static
        dev = str(self.device)
        idx = int(dev.split(':')[1]) if ':' in dev else 0
        self.jdev = jax.devices()[idx]
        assert self.jdev.platform == 'gpu', self.jdev
        _install_capture()
        self.jnp, self.jax = jnp, jax
        fdt = jnp.bfloat16 if self.dtype == torch.bfloat16 else jnp.float32
        self.model = vp.get_model(s['model_name'], fprop_dtype=fdt)
        with jax.default_device(self.jdev):
            self.state = vp.load_pretrained_weights(s['model_name'], checkpoint_path=s['weights'])
        self.state = jax.device_put(self.state, self.jdev)
        n_params = sum(int(np.prod(x.shape)) for x in jax.tree_util.tree_leaves(self.state))
        self._fns = {}
        self.load_info = dict(loader=f'videoprism.models.get_model({s["model_name"]}, fprop_dtype={fdt.__name__}) + '
                              f'load_pretrained_weights(npz) @{VIDEOPRISM_COMMIT[:7]}', n_params=n_params,
                              capture='Repeat scan body returns per-layer outputs (sow intermediates)',
                              jax=jax.__version__, matmul_precision='highest')

    def layer_names(self):
        s = self.static
        return [f'spatial_{i + 1:02d}' for i in range(s['n_spatial'])] + \
               [f'temporal_{i + 1:02d}' for i in range(s['n_temporal'])]

    def hook_desc(self):
        return ('spatial/temporal transformer block outputs inside the official scan (before spatial_ln / '
                'temporal_ln); temporal (N,T,D) transposed to (T,h,w,D)')

    def norm_desc(self):
        return 'official RGB [0,1], no normalisation; content 384 zero-padded (value 0) to 396'

    def image_mode_desc(self):
        return 'T==1: single frame, official temporal table resized to 1, 1 slice'

    def t_out(self, t):
        return t

    def _fn(self, shape):
        if shape not in self._fns:
            jax = self.jax
            model = self.model

            def f(state, x):
                (emb, _), inter = model.apply(state, x, train=False, mutable=['intermediates'])
                return emb, inter['intermediates']

            self._fns[shape] = jax.jit(f)
        return self._fns[shape]

    def _to_torch(self, a):
        a = a.block_until_ready()
        try:
            t = torch.from_dlpack(a)
            if t.is_cuda:
                torch.cuda.synchronize(t.device)
            return t
        except Exception:
            return torch.from_numpy(np.asarray(a.astype(self.jnp.float32))).to(self.device)

    def run_official(self, x01, capture: bool):
        """x01 (T,3,H,W) torch [0,1] -> (embeddings, intermediates) from the official model.apply."""
        jnp = self.jnp
        x = x01.permute(0, 2, 3, 1)[None].float().cpu().numpy()
        x = self.jax.device_put(jnp.asarray(x), self.jdev)
        _PATCHED['enabled'] = capture
        try:
            if capture:
                return self._fn(tuple(x.shape))(self.state, x)
            return self.jax.jit(lambda s, v: self.model.apply(s, v, train=False))(self.state, x)
        finally:
            _PATCHED['enabled'] = True

    def _forward(self, x01, geo, image_mode, capture, last_layer):
        t = x01.shape[0]
        gh, gw = geo['grid']
        d = self.static['dim']
        emb, inter = self.run_official(x01, capture=True)
        sp = inter['spatial_encoder']['transformers_stack']['Repeat_0']['layer_outputs'][0]
        tp = inter['temporal_encoder']['transformers_stack']['Repeat_0']['layer_outputs'][0]
        ns, nt = self.static['n_spatial'], self.static['n_temporal']
        assert sp.shape == (ns, t, gh * gw, d) and tp.shape == (nt, gh * gw, t, d), (sp.shape, tp.shape)
        for i in range(ns):
            capture(i, self._to_torch(sp[i]).reshape(t, gh, gw, d))
        for j in range(nt):
            capture(ns + j, self._to_torch(tp[j]).transpose(0, 1).reshape(t, gh, gw, d))
        self.last_embeddings = emb

    def reset_peak(self):
        pass

    def peak_mem_gb(self):
        st = self.jdev.memory_stats() or {}
        return st.get('peak_bytes_in_use', 0) / 2**30
