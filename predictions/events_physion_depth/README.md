# predictions/events_physion_depth

- `intphys/<model>/oof_predictions.csv` - out-of-fold predictions of the IntPhys v3 readouts. Columns: `row` (model), `dataset`
  (intphys2 = paper; intphys_dev = auxiliary), `head` (R0 Mean linear, R1 Stats MLP, R2-LSE LSE, R2-topk, R2b, R3 Attention),
  `seed` (repetition 0-2), `fold` (outer fold), `clip_id`, `label` (1 = impossible), `logit` (continuous score, higher = impossible),
  `threshold` (inner-fold decision threshold), `quad_id`, `group_key`, `law`, `difficulty`, `control` (main = paper condition).
  `per_law.csv`, `per_difficulty.csv`, `metrics.json` - stored summaries of the original run (with bootstrap CIs).
- `ssv2/ssv2_collision_predictions.csv` - per-video dev and test probabilities. Columns: `model`, `head` / `readout`, `split`,
  `video_id`, `y_true` (1 = collision, rule-based weak label), `class_id` (SSv2 template id), `ensemble_probability`
  (mean over the three training seeds; R0 has a single fit), `threshold` (dev Youden threshold), `y_pred`, `prob_seed<seed>`.
- `intphys2_pca_features/` - pooled features and PCA coordinates for Figures 7-10: `labels.csv` (row order of all arrays),
  `layers.csv` (figure layer per model; `layer_index` in the npz files is 0-based, e.g. DINOv3 L18 = 17, VGGT L6 = 6),
  `<model>/figure_layer_pooled.npz` (time-mean and mean |delta| features of the figure layer, float32), `<model>/pca_tsne.npz`
  (50 PCA components, variance ratios and t-SNE for raw / quadruplet-centred, mean / delta), `<model>/coords_<rep>_<norm>.csv`,
  `<model>/pca_explained_variance.csv`, `separation_check.csv` (best single-axis AUROC per law).
  `optional_all_layers/<model>_pooled_all_layers.npz` (3.6 GB) holds the same pooling for every layer and noise level; the original
  per-time-step features were deleted, so this is the only surviving IntPhys2 feature data.
- `physion/`, `depth/` - see the README in each folder.
- Genesis future-state predictions: `readouts/interventions_editors/fixed_future_heads/<model>/<scene>_<seed>_<target>/future_head_predictions_all_rows.npz`.
