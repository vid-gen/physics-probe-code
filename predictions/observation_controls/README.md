# Per-sample predictions: observation controls (Figure 5, Table 19)

`genesis_regression_predictions.csv.gz` (mass, mean speed, friction, signed vx/vy) and `genesis_material_predictions.csv.gz`
(six-class material). Every video of every split is listed for each split seed (train/val/test), so the test metrics can be recomputed
(R^2 on `split == test`, or macro recall = balanced accuracy for material; mean over the three split seeds).

Columns
- `model`: dinov3_vitl16, vjepa21_vitl, qwen3vl_8b_vis (Qwen3-VL-8B vision tower before the merger), vggt_1b, ltx25_22b (LTX-2.5), cosmos25_2b (Cosmos-Predict2.5-2B post-trained)
- `target`: mass_log10, speed_mean, friction, vx, vy, material
- `condition`: normal, static (first frame repeated), terminal (last frame repeated), shuffle, reverse, yaw35, elev15, box, cylinder
- `setting`: `original` (normal condition; = Fixed and Refit of the Original row), `fixed` (original heads applied to the changed condition), `refit`
- `readout`: mlp (reported in the paper) or ridge
- `split_seed`: 91801 / 91802 / 91803 (grouped partitions); `split`: train / val / test for that seed
- `layer`, `layer_idx0`: the common selected layer of the head that produced the prediction (1-based block number / axis position)
- `episode_id`: sample ID (see manifests/observation_controls/)
- regression: `truth` (target over the observation window, world coordinates for vx/vy), `prediction`
- material: `truth_class`, `predicted_class` (0 metal, 1 wood, 2 plastic, 3 rubber, 4 glass, 5 stone), `score_0..5` (MLP logits / ridge one-hot scores)

Coverage: all MLP cells (Figure 5, Table 19) and all material ridge cells; ridge regression predictions are included for the Fixed cells.
Per-sample ridge predictions of the Original / Refit regression cells at the common layer were not saved by the runs (only the
summary scores and the heads); see DELETED_MATERIALS_AND_REBUILD.md.
For DINOv3-L and VGGT-1B, `shuffle` / `reverse` give the same scores as `normal` (per-frame encoding with temporal averaging makes the pooled features order-invariant).
