# Per-sample predictions: visual object properties, readout type, layers and model size

Covers Table 2 (ABO mass, PACO material), Table 10 (ABO material pairs), Table 20 and Figure 2 (final-block linear vs MLP readouts),
Figure 3 (layer-wise curves) and Figures 4 / 11 (model size). Rows of Table 2 that come from the full-PACO supplement
(PACO material of VideoPrism-L, VideoMAEv2-g, MiniMax-H3 and LTX-2.5; ABO mass of LTX-2.5) are in
`supplement_full_paco_20261112/predictions/` and are not duplicated here.
Every number can be recomputed with `replay/visual_properties_layers_scale/replay_level1.py`.

Absolute image paths were removed from all files (`rgb_path_abs`, `mask_path_abs` columns dropped); other path strings are
written as `<DATA_ROOT>/...` or `<OUTPUT_ROOT>/...`. Layer keys: `L<k>` = output of transformer block k (1-based);
`enc` = VGGT patch-encoder output; `_s<sigma>` = noise level of generative backbones; `S<k>` = FLUX single-stream block;
Video Depth Anything-B keys name its four temporal modules.

## Folders
| Folder | Content |
|---|---|
| `single_image/<model>/abo_mass_ridge_<key>.parquet` | ABO mass, ridge readout at the validation-selected key, one row per image. `protocol` = `in_domain_test` (random split, 216 test images) or `loco` (leave-one-category-out, 49 categories, 2,045 images); `condition` = split / held-out category; `gt_log2`, `pred_log2` (log2 kg), `abs_err_log2`, `const_pred_log2` (training-mean baseline), `fold_alpha` (ridge alpha of that fold). Metric: mean `abs_err_log2`. |
| `single_image/<model>/{paco,abo}_material_pairs_R0R1R3.parquet` | Material-pair predictions at the validation-selected key. One row per test pair and readout: `readout` = `R3` (LDA, used in the paper), `R1` (logistic regression), `R0` (cosine). `split_name` = `S1` (seen materials), `S2_f<k>` (material hold-out fold k) or `S3` (same-category pairs); `test_kind` = `unseen_unseen` for the held-out metric; `label` (1 = same material), `score` (cosine of projected features), `pred` (score >= validation threshold). Metric: balanced accuracy; held-out = mean over folds 0-2 (PACO) or 0-3 (ABO). |
| `single_image/<model>/*_metrics*.csv`, `*_summary.json`, `*_hyperparams.csv` | metrics written by the original run (all candidate keys in `metrics_R3_allkeys.csv`). |
| `layerwise/<model>/abo_mass_ridge_all_layers/<key>.parquet` | as above, for every block of DINOv3 ViT-L/16, V-JEPA 2.1 ViT-L, Qwen3-VL-8B vision tower, LTX-2.5, VGGT-1B, Cosmos-Predict2.5-2B (Figure 3 mass curves, Table 2 / 20 mass ridge). |
| `layerwise/<model>/abo_mass_mlp_all_layers/<key>/predictions.parquet` | mass MLP (3-seed ensemble) on the random split for every block (`pred_s0..2` = single seeds; `h`, `p`, `wd` = selected configuration). Table 20 uses the final block. |
| `layerwise/<model>/paco_material_lda_selected_layer_pairs_R0R1R3.parquet` | PACO pair predictions at the validation-selected block (Table 2). Pair predictions were saved only for that block; `paco_material_lda_metrics_R3_allkeys.csv` holds the test metrics of every block (Figure 3 material curves; Table 20 final-block LDA where the final block was not selected). |
| `layerwise/<model>/paco_material_mlp_final_block/<key>/<split>/predictions.parquet` | material MLP (supervised contrastive projection) pair predictions at the final block (`readout` = `R4`). |
| `layerwise/ltx25_22b/...` | LTX-2.5 layer-wise run on its own, smaller PACO pair subset (8,229 seen / 6,978 held-out test pairs). Figures 2(b) and 3 plot these values; Table 20 prints the full-PACO values instead. |
| `layerwise/layerwise_all.csv` | long table of every layer-wise number (model, task, key, layer, depth %, readout, set, protocol, seed, metric, value). |
| `genesis_friction/<model>/layerwise_<model>.json` | Genesis friction set (128 videos, 32 groups, 3 grouped splits, seeds 91801-91803): per-layer validation/test R2 for mean speed and friction, ridge and MLP. |
| `genesis_friction/<model>/mlp/friction_<seed>/<target>/predictions_mlp.npz` | MLP predictions of every layer for all 128 videos: `prediction` (layers x 128), `truth`, `split`, `episode_id`, `group`, `layer`. `predictions_mlp_fixed.npz` = fixed 400-epoch configuration (not used in the paper). |
| `genesis_friction/<model>/ridge/<seed>_pca16_ordered_target/<target>/predictions.npz` | ridge predictions at the validation-selected layer (`truth`, `prediction`, `constant`, `split`, ids). Final-block ridge values come from the json above. |
| `model_size/<model>/...` | extra files for Figures 4 / 11: DINOv3 S/B/H+/7B mass MLP (final block), DINOv3 material MLP (final block), V-JEPA 2.1 B/g/G mass MLP (`predictions_all_configs.parquet`; the selected configuration is in `selected_per_fold.csv`) and material MLP; `video_encoders_per_layer_material.csv` gives V-JEPA 2.1 G final-block LDA (its pair predictions exist only for the selected block). |

Model ids: dinov3_vit{s,b,l,h+=h16plus,7b}16 = DINOv3 ViT-S/B/L/H+/7B; vjepa21_vit{b,l,g,G} = V-JEPA 2.1; qwen3vl_8b_vis = Qwen3-VL-8B vision tower before the merger;
ltx25_22b = LTX-2.5; cosmos25_2b = Cosmos-Predict2.5-2B (post-trained); vggt_1b = VGGT-1B; sam3 = SAM3; siglip2_base_512 = SigLIP 2 Base (512);
moge2_vitl = MoGe-2 ViT-L; flux_schnell = FLUX.1-schnell; mae_vitl16 = MAE ViT-L/16; wow_1p3b = WoW-1-Wan-1.3B; vda_b = Video Depth Anything-B;
videoprism_l = VideoPrism Large; videomaev2_g = VideoMAEv2 ViT-g; minimax_h3 = MiniMax-H3 (video).
