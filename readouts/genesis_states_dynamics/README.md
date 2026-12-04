# readouts/genesis_states_dynamics

Ridge readout heads behind Tables 4 and 13 (physical states and parameters) and Table 14 (motion direction).
Only the normal-frame-order condition is used by these tables (there is no Fixed/Refit distinction here; the
observation-control heads are in `readouts/observation_controls/`, the future-state heads in `readouts/interventions_editors/`).

## Archive layout

**Tables 4 and 13.** After extracting the released readout ZIPs, use the following directory for the Genesis state and parameter heads.

`table3_table14_first_round/<config_id>/<task>_<seed>_pca16_ordered_<pool>/<target>/`
* `locked_head.npz`: `pp_mean`, `pp_scale` (standardization fitted on train+val), `components` (16 x D PCA basis),
  `mean`, `weight`, `intercept` (ridge in PCA space), `head_kind`.
  Prediction: `z = ((x - pp_mean) / pp_scale) @ components.T ; y = (z - mean) @ weight + intercept`.
* `summary.json`: selected `setting` (`layer` counted from 1, `alpha`, `val_loss`), test metrics, constant-baseline metrics,
  group bootstrap, and the per-layer test curve `all_layers` (shown for transparency, never used for selection).
* `validation_grid.json`: the full selection log (every layer x alpha validation loss).
* `feature_axis.json` (generative and image-encoder pipelines): names of the feature axis; index = `setting.layer - 1`.
  Generative models use a joint axis `t<noise>/blocks.<i>` (noise outer, block inner; noise t0,t150,t255,t420,t671 = 0, 0.150,
  0.255, 0.420, 0.671). Video encoders (`vjepa2_vitg_256`, `videomaev2_g`, `qwen3vl_8b_vis`) have no file: index = block index (0-based).
* `<pool>` = `target` (target-mask weighted mean) except the direction scenario (`delta`).
* `selected_heads_index.csv`: one line per head (model, task, target, partition, selected layer, alpha, validation loss, test R2).

Coverage: 10 models x 26 targets x 3 partitions = 780 heads (Table 13; Table 4 uses 11 of the 26 targets).

**Table 14.** The direction heads are in this archive directory.

`table15_direction/<config_id>/direction_<seed>_pca16_ordered_delta/direction/`: same files; the ridge output is (cos, sin) of the
direction angle (weight has 2 columns). 6 models x 3 partitions.

Candidate settings that were not selected have no weights; their validation losses are in `validation_grid.json`.
Preprocessing (scaler, PCA) is stored inside each head. Hyperparameter grid: alpha in {1e-3, 1e-2, ..., 1e3}.
