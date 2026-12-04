# Readouts: interventions (fixed future and context heads)

| folder | used for |
|---|---|
| `fixed_future_heads/<model>/<scene>_<seed>_<future>/` | Fixed future readouts of the pooled interventions (Table 20 "Future" column and all deletion / exchange / control ratios; Figure 6(a)(b)). **Also the source of Table 5, Genesis columns** (three-seed mean test R^2 in `selection_summary.json:metrics.r2`): Disp. = `mass_<seed>_future_displacement`, Ang. = `rotation_<seed>_future_omega` (signed angular velocity over the prediction window), Rot. = `rotation_<seed>_future_angle` (signed accumulated rotation). The `future_omega` heads are not used by the interventions. |
| `fixed_context_heads/<model>/<scene>_<seed>_<future>/readability_heads.npz` | Fixed readouts of the edited and non-target variables in the same PCA16 space (Table 20 "Edited" and "Non-target" columns; Figure 6(a) x-axis). |
| `native_vjepa21/` | Fixed context and future readouts of the native V-JEPA 2.1-L predictor experiment (Table 21, Figure 6(c)); see its README. |

## Fixed future heads
Files per folder:
- `future_head.npz` — the locked head: per-feature standardisation `pp_mean`, `pp_scale` (fitted on train+val), PCA
  `components` (16 x D, fitted on train+val after standardisation), ridge `mean` (16), `intercept`, `weight` (16), `head_kind`.
  Prediction: `z = ((x - pp_mean) / pp_scale) @ components.T; y = (z - mean) @ weight + intercept`, x = pooled feature of the selected layer.
- `future_head_info.json` — selected layer (1-based as in the original summaries, and 0-based index), layer name, ridge alpha.
- `selection_summary.json` — the original readout summary: selected setting, test metrics (r2, mae, ...), constant
  baseline, bootstrap interval over base-condition groups, per-layer results (`all_layers`).
- `selection_validation_grid.json` — validation loss of every (layer, alpha) candidate; selection = minimum validation loss
  (ties: lower layer, then alpha), refit on train+val; the test split is never used for selection.
- `future_head_predictions_all_rows.npz` — the head's prediction for every row of the scene (manifest order).
Protocol: Genesis readout protocol (`genesis_protocol/physics_clearcontrast/readouts.py:run_feature`, GPU port
`pooled/readout/gpu_readout.py`), features `ordered_target` (target-mask pooled), layers = all blocks of the model
(diffusion models: all blocks at the selected noise level), ridge alphas {1e-3, ..., 1e3}.
Note on layer numbering: `layer_1based` follows the original summaries (1 = first block); subtract 1 to index the
feature axis.

## Fixed context heads
`readability_heads.npz` holds one ridge head (alpha = 1) per variable, fitted on the unedited dev (train+val) PCA16
coordinates: keys `<variable>__mean`, `<variable>__intercept`, `<variable>__weight`; prediction
`(z - mean) @ weight + intercept`.  Variables: the scene parameter, the state, the control (terminal y or sin 2psi) and the
future target.  The `edited_refit_r2` values in the per-seed summaries come from heads refitted on edited dev features and
are not stored (they are not printed in the paper).

Not released: candidate heads of non-selected layers (only the selection grids); the layer features themselves (deleted).
