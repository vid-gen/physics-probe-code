# readouts/audio_tactile

All readouts are trained once per configuration (no separate Fixed / Refit variants in this area).

## audio/
- `selected_configs_paper.csv` - the configuration behind every table row: pool, stored and real layer, validation metric
  used for selection, test mean / SD, number of runs, source results file, prediction and readout files.
- `distance_central_mic_linear/*.pt` (Table 17; 15 per configuration = seeds 0-2 x folds 0-4): multinomial logistic regression
  `coef` (4 x D), `intercept`, chosen `C` and grid, feature standardisation `feat_mean` / `feat_std` (fitted on training objects),
  `test_rows`, class map `classes_distance_mm`, prediction rule `logits = ((x - feat_mean) / feat_std) @ coef.T + intercept`.
- `material_heldout_linear_projection/*.pt` (Table 12; seeds 0-2 x 4 held-out materials): `state_dict` of the linear projection
  (D -> 256), learned `log_scale` (temperature) and `bias`, meta (input transform: row L2-normalisation, architecture,
  best epoch, validation AUROC, training hyper-parameters).
- `material_multiclass_object_heldout_linear/*.pt` (Table 13; one file per configuration with 5 folds): per fold `W`, `b`,
  standardisation `mean` / `std`, chosen `C`, test objects; class order Ceramic, Metal, Plastic, Glass.
- `selection_logs/` - per-run results of every candidate pool / layer (`results.csv`, `summary*.csv`, `run_config.json`,
  `mlp_layers.json`, `h2_layer_selection.json`). Selection rule: highest mean validation metric over all runs, ties ->
  shallower layer, then mean pooling. Candidate readouts are not shipped, only these logs.
The log-mel and RMS baselines have no pooling/layer; their features are computed directly from the clips.

## tactile/
`<configuration>/partition{0,1,2}/contrastive_projection/`: `W_fold{0-4}.pt` (bias-free projection `weight` 128 x d, best epoch,
validation AUROC, hyper-parameters, training / validation materials), `curve_fold*.csv` (validation AUROC per epoch),
`rows_train.csv`, `rows_threshold.csv` (validation-selected thresholds). The pixel baseline additionally has
`xform_fold{0-4}.pt` = PCA (mean, components 2048 x 768) fitted on the training materials of the fold.
`<configuration>/partition*/cosine/rows_threshold.csv` - thresholds of the untrained cosine readout (no parameters).
Inputs to W are L2-normalised press features (mean of 5 frames, final layer, patch-token mean).
`configs_and_metrics.csv` maps configurations to paper rows and lists the pooled AUROC per partition and readout.
