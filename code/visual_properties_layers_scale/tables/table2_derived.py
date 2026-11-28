"""Derived columns of Table 2 (Rank, Retained, bar lengths) from the displayed 3-decimal scores.

Input: table2_displayed_scores.csv (same folder). The scores themselves are recomputed from the
released per-sample predictions by replay/visual_properties_layers_scale/replay_level1.py.
Rules (Appendix "Aggregation and Uncertainty"):
  Retained (mass)     = (3.444 - category held-out MAE) / (3.419 - random-split MAE)
  Retained (material) = (held-out accuracy - 0.5) / (seen accuracy - 0.5)
  gray flag           = random-split MAE > 1.2 (mass) or seen accuracy < 0.70 (material)
  Rank                = rank of the mean of the four per-column ranks (ties averaged); equal means share the lower rank
  bar length          = gain over the baseline / best gain in the column
"""
import os, pandas as pd
from scipy.stats import rankdata
d = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'table2_displayed_scores.csv'))
d['mass_retained'] = ((3.444 - d.mass_category_heldout_mae) / (3.419 - d.mass_random_mae)).round(2)
d['material_retained'] = ((d.material_heldout_bacc - 0.5) / (d.material_seen_bacc - 0.5)).round(2)
d['mass_retained_gray'] = d.mass_random_mae > 1.2
d['material_retained_gray'] = d.material_seen_bacc < 0.70
r = (rankdata(d.mass_random_mae) + rankdata(d.mass_category_heldout_mae) + rankdata(-d.material_seen_bacc) + rankdata(-d.material_heldout_bacc)) / 4
d['mean_rank'] = r; d['rank'] = rankdata(r, method='min').astype(int)
for c, base in [('mass_random_mae', 3.419), ('mass_category_heldout_mae', 3.444)]:
    g = base - d[c]; d['bar_' + c] = (g / g.max()).round(3)
for c in ['material_seen_bacc', 'material_heldout_bacc']:
    g = d[c] - 0.5; d['bar_' + c] = (g / g.max()).round(3)
print(d.sort_values('mean_rank').to_string(index=False))
