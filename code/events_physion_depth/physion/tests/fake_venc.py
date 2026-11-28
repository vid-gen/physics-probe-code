"""CPU fake encoder with the venc interface. Token (t,h,w) feature d = (patch-mean of red channel over the tubelet) * (d+1) + layer.
Uses venc.common.geometry_for + Encoder.prepare so geometry/padding are the real ones."""
import sys
import torch
import torch.nn.functional as F
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__)))))
from venc.common import geometry_for, Encoder

SPECS = {
    'fake_p16_t2': dict(family='fake', n_layers=3, dim=4, patch=16, tubelet=2, input_res=384, env='x', weights='', source='fake'),
    'fake_p18_t1_pad': dict(family='videoprism', n_layers=2, dim=4, patch=18, tubelet=1, input_res=396, content_res=384, env='x', weights='', source='fake'),
    'fake_p14_t2': dict(family='fake', n_layers=2, dim=4, patch=14, tubelet=2, input_res=392, env='x', weights='', source='fake'),
}


class FakeEncoder(Encoder):
    def __init__(self, ckpt_id, device='cpu', dtype=torch.bfloat16):
        self.ckpt_id = ckpt_id
        self.static = dict(SPECS[ckpt_id])
        self.device = torch.device('cpu')
        self.dtype = dtype
        self.load_info = {}
        self.spec = dict(ckpt_id=ckpt_id, n_layers=self.static['n_layers'], dim=self.static['dim'],
                         patch=self.static['patch'], tubelet=self.static['tubelet'], dtype='fake')

    def _forward(self, x01, geo, image_mode, capture, last_layer):
        p, tb = self.static['patch'], self.static['tubelet']
        r = F.avg_pool2d(x01[:, :1], p)[:, 0]
        r = r.reshape(-1, tb, *r.shape[1:]).mean(1)
        d = torch.arange(1, self.static['dim'] + 1, dtype=torch.float32)
        for i in range(self.static['n_layers']):
            capture(i, (r[..., None] * d + i).to(torch.bfloat16))


def load_encoder(ckpt_id, device='cpu', dtype=torch.bfloat16):
    return FakeEncoder(ckpt_id, device=device, dtype=dtype)
