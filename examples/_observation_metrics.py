"""NumPy metrics copied verbatim from the original evaluation modules.

The original modules also import training/GPU dependencies; these exact functions
provide a small CPU evaluation entry point. Source locations are recorded below.
"""
import numpy as np


# Source: code/observation_controls/project/paper_runs_20261108_night/temporal_controls/readout/genesis_tc.py

def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))

# Source: code/observation_controls/project/paper_runs_20261109_genesis_material/material_readout/readout/m_cls.py

def confusion(y, pred, k):
    y, pred = np.asarray(y, dtype=int), np.asarray(pred, dtype=int)
    if y.shape != pred.shape or not len(y):
        raise ValueError('Nonempty equally shaped truth/prediction required')
    if min(y.min(), pred.min()) < 0 or max(y.max(), pred.max()) >= k:
        raise ValueError('Class index out of range')
    return np.bincount(y * k + pred, minlength=k * k).reshape(k, k)

def balanced_accuracy(y, pred, k):
    cm = confusion(y, pred, k)
    if np.any(cm.sum(1) == 0):
        raise ValueError('Balanced accuracy requires every class in evaluation')
    return float(np.mean(np.diag(cm) / cm.sum(1)))
