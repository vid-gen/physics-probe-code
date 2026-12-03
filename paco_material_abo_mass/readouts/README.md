# Read-outs (heads, weights, pre-processing, selection logs)

Every file in the run's `heads/` and `weights/` folders was checked one by one: `HEADS_AND_WEIGHTS_INVENTORY.csv` lists all 5,697
original files with their status - `released` (3,381; path in this folder), `deduplicated` (2,040; byte-identical second copies that the
original run kept under `heads/material_mlp` for the two video encoders, about 5.2 GB; `DEDUPLICATED_FILES.csv` maps each to the released
file), or `not_released_old_subset_reproduction` (276 files, 1.4 GB: read-outs re-trained on the previous, smaller
instance lists only to prove that the pipeline reproduces the old numbers; their outcome is in `../acceptance/`).
There is no Fixed/Refit distinction in this run: every read-out is trained on the training pairs of its own split and evaluated once.

## Layout `<model>/<readout set>/`
| Readout set | Content |
|---|---|
| `paco_unified` | validation-selected layer (and noise level for the generative models) among the candidate layers; `heads/<key>/head.npz` + `head.json`; `selection/candidates.csv` (validation and report-only test scores of every candidate), `selected.json` (rule and choice), `hyperparams.csv` (per split: thresholds, logistic C, pair counts), `model_info.json`, `run_union.json` (exclusion set used) |
| `paco_last_layer` | final block, same read-outs (LTX-2.5: identical to `paco_unified`, whose selected layer is the final block) |
| `paco_layerwise` | all layers with validation selection (heads of the selected layer; per-layer metrics in `../predictions/.../metrics_R3_allkeys.csv`; `selection/layerwise.json`, `noise_level_used.txt`) |
| `paco_sensitivity_min4` | ">= 4 hard cells" sensitivity read-out (original rule, LDA head) - not used in the paper |
| `paco_mlp_all_layers` (video encoders), `paco_layerwise_mlp` (LTX-2.5, MiniMax-H3), `paco_mlp_unified_selected_layer` (LTX-2.5) | material MLP per `<layer>/<split>/`: `weights/<h>_<dropout>_<wd>_s{0,1,2}.pt` (state dicts of the selected combination, 3 seeds), `unit.json` (selected combination, validation threshold, pair counts), `hyperparams.csv` (all 8 combinations x 3 seeds with validation AUROC = selection log) |
| `abo_mass_unified_ridge` (LTX-2.5) | ridge heads of all 25 candidate keys (`head.npz`: per fold standardisation mean/scale, coefficients, intercept, alpha; `fold_names` = random split + 49 held-out categories) and the selection log |
| `abo_mass_unified_mlp` (LTX-2.5) | mass MLP heads of the selected key (`fold_*.pt`: 3 seed state dicts, scaler mean/scale, configuration, prediction rule), per-fold selected hyper-parameters and validation curves |
| `abo_mass_layerwise` (LTX-2.5) | ridge heads of all 48 layers, MLP heads of all 48 layers (random split) and of the best / anchor layers for all folds, selection files |

## Using a head
* Linear PACO heads: `mass_probe.v2_fair.readout.save_heads.replay_material(head_dir, F, split, readout, ia, ib)` (released code) returns
  the `score` column of the predictions for feature matrix `F` and pair indices; keys in `head.npz` are `<split>__<readout>__<param>`
  (R3: `pca_mean, pca_comps, pca_scale, lda_xbar, lda_scalings, threshold`; R1: `scaler_mean, scaler_scale, w, b, C, threshold`;
  R0: `threshold`). Features are L2-normalised before PCA for R3.
* Ridge mass heads: `save_heads.replay_ridge(head_dir, X, fold)`.
* Material MLP: `code/*/material_mlp/batched_head.py` architecture (Linear-GELU-Dropout-Linear-GELU-Dropout-Linear to 64-d, L2-normalised);
  score = cosine of the two projected instances averaged over the 3 seeds; decision threshold in `unit.json`.
  Input pre-processing = L2 normalisation followed by a standardisation whose mean/scale are fitted on the training instances of the
  split (`material_mlp/m2_mlp.py`, function `preprocess`). The run did not store this mean/scale; it is a deterministic function
  of the (deleted) features and is recomputed when the features are re-extracted. The weights alone therefore cannot be applied to new
  features without re-extracting the training instances of the split.
* Mass MLP: see the `rule` / `arch` fields stored in each `.pt` (pred log2 kg = mean over seeds of module((x - mean) / scale)).
