# Readouts: observation controls (Figure 5, Table 18)

Readout heads behind every Fixed / Refit cell of Figure 5 and Table 18 (six control models: DINOv3 ViT-L/16,
V-JEPA 2.1 ViT-L, Qwen3-VL-8B vision tower before the merger, VGGT-1B, LTX-2.5, Cosmos-Predict2.5-2B post-trained).
The paper reports the MLP readouts; the ridge readouts trained in the same runs are included for completeness.

## Protocol (identical for every condition)
- Features: target-mask pooled features of every block; 32-frame models use frames 0-31, LTX-2.5 and Cosmos frames 0-32
  (diffusion models at noise level t671).
- Preprocessing: standardise -> PCA to 16 dimensions, fitted on train+validation of the split.
- Ridge: alpha selected on validation per layer, refit on train+validation.
- MLP: 16 -> 128 -> 1 (regression) or 16 -> 128 -> 6 (material, softmax cross-entropy), AdamW lr 1e-3; weight decay in
  {0.01, 0.1, 1.0} x epochs in {100, 200, 400, 800, 1600} selected on validation per layer; init seed = split seed + layer index + 1;
  refit on train+validation with the selected configuration.
- Layer: one common layer per model x target x readout x condition = best mean validation score over the three grouped splits
  (seeds 91801, 91802, 91803). The test split is never used for selection.
- Fixed = the heads trained on the original (normal) condition, with their layer, preprocessing and parameters unchanged.
  They are stored ONCE under `*/fixed/` and reused for every Fixed cell of every condition.
- Refit = heads retrained (layer and hyper-parameters reselected) on the changed condition: `*/refit/<condition>/`.

## Layout
```
genesis_regression/fixed/<model>/<target>/{mlp,ridge}_seed{91801,91802,91803}.npz          Fixed heads (= Original row)
genesis_regression/refit/<condition>/<model>/<target>/{mlp,ridge}_seed<seed>.npz           Refit heads
genesis_material/fixed/<model>/{mlp,ridge}_seed<seed>.npz
genesis_material/refit/<condition>/<model>/{mlp,ridge}_seed<seed>.npz
heads_index.csv           one row per head file (model, target, condition, role, readout, seed, layer)
layer_selection.csv       selected common layer, 3-split mean validation and test score, per-split selected layers, for every cell
selection_logs/*.jsonl.gz  per-layer search logs of the runs (all layers, all seeds; hyper-parameter validation grids;
                          Fixed evaluation logs). Each line = {"file": original relative path, "content": original JSON}.
apply_head.py             how to apply a regression head; material heads load with material_readout/readout/m_cls.predict
```
targets: `mass_log10` (mass, log10 kg; varying-mass trajectories), `speed_mean` and `friction` (varying-friction trajectories),
`vx`, `vy` (signed velocity, constant-velocity trajectories, world coordinates), `material` (six classes: metal, wood, plastic, rubber, glass, stone).
conditions: `static` = first frame repeated, `terminal` = last frame repeated, `shuffle` = two-frame block shuffle, `reverse`,
`yaw35`, `elev15` (re-rendered cameras), `box`, `cylinder` (new-shape data).

## Head file keys
Regression: `pre_pp_mean`, `pre_pp_scale`, `pre_components` (preprocessing of the selected layer); ridge `head_alpha`, `head_mean`,
`head_weight`, `head_intercept`; MLP `head_0.weight`, `head_0.bias`, `head_2.weight`, `head_2.bias`, `head_label_mean`,
`head_label_scale`, `head_wd`, `head_epochs`, `head_init_seed`; plus `model`, `target`, `condition`, `readout`, `split_seed`,
`layer_number` (1-based block index; VGGT 0 = patch-encoder output), `layer_idx0` (position on the feature axis).
Material: the original standalone head files (`pp_mean`, `pp_scale`, `components`, weights, `classes`, `wd`, `epochs`, ...) plus the same metadata keys.

## Notes
- Only the selected layer of each head is released; the other layers' heads were candidates of the layer search (their scores
  are in `layer_selection.csv` / `selection_logs/`).
- For DINOv3-L and VGGT-1B (per-frame encoders averaged over time) the shuffle and reverse features equal the normal features,
  so their Refit heads for these conditions reproduce the Original scores (structural, not a copy).
- The Genesis synthetic-material set is separable from appearance alone (first-frame pixel-statistics MLP baseline = 1.000);
  material Refit scores are near ceiling, the informative material column is Fixed.
- Earlier versions of these controls (2026-11-05 ridge-only temporal controls, 2026-11-07 shape controls with candidate layers)
  were superseded by the protocol above and are not released.
