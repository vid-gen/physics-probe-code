"""Level-3 replay: apply the released ridge head to freshly extracted features and compare with the released predictions.

Model: DINOv3 ViT-L/16, block 24 (final block), ABO mass, random-split test images (216).
Inputs: a v2_fair feature store written by 00_extract.py (--model dinov3_vitl16 --task mass136 --positions L24),
the released head readouts/visual_properties_layers_scale/layerwise/dinov3_vitl16/abo_mass_ridge/heads_all_layers/L24/head.npz
and the released predictions predictions/visual_properties_layers_scale/layerwise/dinov3_vitl16/abo_mass_ridge_all_layers/L24.parquet.
Every image that is in the feature store and has a released prediction is compared: random-split test images with the
`in_domain_test` head, all other images with the head of their leave-one-category-out fold (`loco_heldout_<category>`).
A smoke run (`00_extract.py --limit 16`, CPU is enough) therefore gives 16 comparisons; a full run gives 216 + 2,045.
Usage: python level3_apply.py --store <features>/mass136/dinov3_vitl16 [--release-root <release folder>] [--out <csv>]
"""
import argparse, os, csv
import numpy as np, pandas as pd
from mass_probe.v2_fair.readout.stores import MassStore

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument('--store', required=True)
ap.add_argument('--release-root', default=os.path.abspath(os.path.join(HERE, '..', '..', '..')))
ap.add_argument('--out', default=os.path.join(HERE, 'level3_errors.csv'))
a = ap.parse_args()
R = a.release_root
head = np.load(os.path.join(R, 'readouts/visual_properties_layers_scale/layerwise/dinov3_vitl16/abo_mass_ridge/heads_all_layers/L24/head.npz'))
names = list(head['fold_names'])
pred = pd.read_parquet(os.path.join(R, 'predictions/visual_properties_layers_scale/layerwise/dinov3_vitl16/abo_mass_ridge_all_layers/L24.parquet'))
st = MassStore.open('dinov3_vitl16', a.store, allow_partial=True)
pred = pred[pred.row_id.isin(set(int(r) for r in st.row_ids))].sort_values(['protocol', 'row_id'])
X = st.load('L24', pred.row_id.values).astype(np.float32).astype(np.float64)
fold = [('in_domain_test' if p == 'in_domain_test' else c) for p, c in zip(pred.protocol, pred.condition)]
idx = np.array([names.index(f) for f in fold])
p = np.einsum('nd,nd->n', (X - head['mean'][idx]) / head['scale'][idx], head['coef'][idx]) + head['intercept'][idx]
err = np.abs(p - pred.pred_log2.values)
n_test = int((pred.protocol == 'in_domain_test').sum())
row = dict(item='Table 2 / Table 19 / Figure 3: DINOv3 ViT-L/16 block 24 ABO mass ridge', level=3, n_samples=len(pred), max_abs_err=float(err.max()),
           metric_paper='0.716 (random-split MAE, full test set)', metric_replay='%d random-split test + %d held-out-category predictions; mean |new - released| = %.2e' % (n_test, len(pred) - n_test, err.mean()),
           status='pass' if err.max() < 1e-3 else 'check', note='fresh feature extraction with the released code + released ridge head of the matching fold; error = |new - released per-image prediction| in log2 kg')
with open(a.out, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(row)); w.writeheader(); w.writerow(row)
print(row)
