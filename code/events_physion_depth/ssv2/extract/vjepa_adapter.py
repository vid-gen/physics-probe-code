"""32 real frames through frozen V-JEPA; per-block pooling, no padding/masks."""
from __future__ import annotations
import numpy as np
import torch
from mass_probe.intphys.frame_io import _genesis_module
from mass_probe.intphys.video_io import pool_time, pool_grid4

class Adapter:
    def __init__(self,row,device='cuda',frames=32):
        assert row in ('vjepa21_vitG','vjepa2_vitg_384')
        assert frames == 32
        self.row,self.frames = row,frames
        self.device = torch.device(device)
        self.base = _genesis_module('vjepa').VJEPAGenesisEncoder(row,dtype='bf16',device=device)
        self.dim = self.base.dim
        self.layers = [f'blocks.{i}' for i in range(self.base.depth)]
        self.sigmas = []
        assert (self.base.depth,self.dim) == ((48,1664) if row == 'vjepa21_vitG' else (40,1408))

    @torch.inference_mode()
    def extract(self,x01):
        assert tuple(x01.shape) == (self.frames,3,384,384) and x01.dtype == torch.float32
        assert torch.isfinite(x01).all() and x01.min() >= 0 and x01.max() <= 1
        t = self.frames//2
        out = {'feat_global':np.empty((len(self.layers),1,t,self.dim),dtype=np.float16),
               'feat_grid4':np.empty((len(self.layers),1,t,16,self.dim),dtype=np.float16)}
        x = self.base.normalize(x01)
        assert tuple(x.shape) == (1,3,self.frames,384,384)
        seen = set()
        def make_hook(i):
            def hook(_module,_inputs,output):
                z = output[0] if isinstance(output,(tuple,list)) else output
                assert tuple(z.shape) == (1,t*24*24,self.dim), (i,z.shape)
                assert i not in seen
                z = z[0].reshape(t,24,24,self.dim)
                out['feat_global'][i,0] = pool_time(z).to('cpu',torch.float16).numpy()
                out['feat_grid4'][i,0] = pool_grid4(z).to('cpu',torch.float16).numpy()
                seen.add(i)
            return hook
        handles = [block.register_forward_hook(make_hook(i)) for i,block in enumerate(self.base.blocks)]
        try:
            with torch.autocast(self.device.type,dtype=torch.bfloat16,enabled=self.device.type=='cuda'):
                if self.base.spec['kind'] == 'repo21':
                    self.base.encoder(x,masks=None)
                else:
                    enc = self.base.encoder
                    h = enc.embeddings(x.permute(0,2,1,3,4))
                    assert tuple(h.shape) == (1,t*24*24,self.dim)
                    for layer in enc.layer:
                        h = layer(h,position_mask=None)[0]
        finally:
            for handle in handles:
                handle.remove()
        assert seen == set(range(len(self.layers)))
        return out

    def describe(self):
        return dict(row=self.row,layers=self.layers,sigmas=[],dim=self.dim,input_shape=[self.frames,3,384,384],
                    token_grid=[self.frames//2,24,24],weights_path=str(self.base.spec['weights']),
                    weights_sha256=self.base.spec['sha256'],precision='bf16 weights and autocast',
                    hook='block residual stream before final norm',attention_mask=None,
                    frames_per_forward=self.frames,max_frames=64,padding=None,
                    temporal_groups=[list(range(i,i+2)) for i in range(0,self.frames,2)])
