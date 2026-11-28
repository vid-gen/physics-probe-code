"""Apply a released observation-control readout head to pooled features of its layer.

Regression heads (readouts/observation_controls/genesis_regression/...):
  z = ((x - pre_pp_mean) / pre_pp_scale) @ pre_components.T          (standardise -> PCA16; fitted on train+val)
  ridge: y = (z - head_mean) @ head_weight + head_intercept
  mlp:   y = MLP(pad16(z)) * head_label_scale + head_label_mean,  MLP = Linear(16,128) -> ReLU -> Linear(128,1) (float32)
  (same formulas as temporal_controls/readout/genesis_tc.apply_heads and the package mlp_math.load_parameters/predict)
Material heads (readouts/observation_controls/genesis_material/...): use the released
  material_readout/readout/m_cls.predict(head_path, x) (ridge: one-hot scores; mlp: logits; class = argmax).
x must be the target-mask pooled feature of the head's layer (layer_number, 1-based; layer_idx0 on the model's feature axis),
extracted with the frame window/condition documented in manifests/observation_controls/condition_frame_indices.json.
"""
import sys
import numpy as np


def predict_regression(head_path, x):
    h = np.load(head_path, allow_pickle=False)
    z = ((np.asarray(x, dtype=np.float64) - h['pre_pp_mean']) / h['pre_pp_scale']) @ h['pre_components'].T
    if str(h['readout']) == 'ridge':
        return (z - h['head_mean']) @ h['head_weight'] + h['head_intercept']
    import torch
    from torch import nn
    net = nn.Sequential(nn.Linear(16, 128), nn.ReLU(), nn.Linear(128, 1))
    net.load_state_dict({k: torch.from_numpy(np.ascontiguousarray(h['head_' + k])) for k in ('0.weight', '0.bias', '2.weight', '2.bias')})
    zz = np.pad(z.astype(np.float32), ((0, 0), (0, 16 - z.shape[1])))
    with torch.no_grad():
        p = net(torch.from_numpy(zz)).numpy().astype(np.float64)
    return (p * h['head_label_scale'] + h['head_label_mean']).ravel()


if __name__ == '__main__':
    hp = sys.argv[1]
    h = np.load(hp)
    x = np.random.default_rng(0).normal(size=(4, h['pre_pp_mean'].shape[-1]))
    print(hp, 'layer', int(h['layer_number']), 'demo predictions on random input:', predict_regression(hp, x))
