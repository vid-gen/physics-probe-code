# Per-sample predictions

`<model>/<readout set>/...` mirrors `../readouts/`. Model folders: `videomaev2_vitg` (VideoMAEv2 ViT-g), `videoprism_large`
(VideoPrism Large), `ltx25` (LTX-2.5, 22B video generator, video branch), `minimax_h3` (MiniMax-H3 video generator).

## PACO material pairs (`predictions.parquet`)
One row per (test pair, split, read-out). Linear sets (`paco_unified`, `paco_last_layer`, `paco_layerwise`, `paco_sensitivity_min4`)
contain the selected layer with read-outs `R0` (cosine similarity), `R1` (logistic regression), `R3` (PCA-whitened 64-d + LDA +
cosine). MLP sets (`paco_mlp_all_layers`, `paco_layerwise_mlp`, `paco_mlp_unified_selected_layer`) contain one file per
`<layer>/<split>/` with read-out `R4` (MLP projection head + cosine, 3-seed ensemble of the selected combination).
| Column | Meaning |
|---|---|
| `pair_id` | `<split>:test:<test_kind>:<group>:<ann_id_a>#<ann_id_b>` |
| `image_id_a/b`, `ann_id_a/b` | PACO image and annotation ids of the two instances (sample id = `<image_id>_<ann_id>`) |
| `same_image`, `is_part_a/b` | pair from one image; instance is an object part |
| `label` | ground truth: 1 = same material, 0 = different |
| `score` | continuous score (cosine for R0/R3/R4, probability for R1) |
| `pred` | binary decision `score >= threshold` (threshold chosen on validation; stored in the head) |
| `split_name` | `S1` seen materials; `S2_f0..f3` held-out material folds; `S3` same-category pairs |
| `fold`, `test_kind` | fold index; `na` (S1/S3) or `seen_seen` / `seen_unseen` / `unseen_unseen` (S2). Held-out results use `unseen_unseen` of folds 0-2 |
| `readout`, `model`, `key` | read-out id, model, layer key (`L<block>` or `L<block>_s<noise level>`) |
`metrics.csv` / `metrics_R3_allkeys.csv` / `summary.json` next to each file are the metrics recorded by the run (`group = all` rows are
the reported values; `metrics_R3_allkeys.csv` holds the LDA metrics of every candidate layer, for which no per-pair file was kept).

## ABO mass (LTX-2.5)
`abo_mass_unified_ridge/keys/<key>/predictions_per_image.parquet`, `abo_mass_layerwise/ridge/keys/<key>/...`: one row per test image and
protocol. `protocol` = `in_domain_test` (random split, 216 images) or `loco` (leave one product category out, 2,045 images),
`condition` = `random_split` or `loco_heldout_<CATEGORY>`; `row_id`, `image_id`, `item_id`, `product_type`; `gt_mass_kg`, `gt_log2`
(ground truth), `pred_mass_kg`, `pred_log2` (prediction), `abs_err_log2`, `const_pred_log2` (constant baseline = training mean), `fold_alpha`
(ridge alpha of the fold); `rgb_path_abs`/`mask_path_abs` are relative to `<DATA_ROOT>`.
`abo_mass_unified_mlp/predictions_per_image.parquet`: same, for the MLP; `seed_mode = ensemble` rows are the reported 3-seed mean
(per-seed rows are included); `predictions_all_configs.parquet` holds every hyper-parameter combination (selection log).
`abo_mass_layerwise/mlp_random_split/<key>/predictions.parquet` and `mlp_all_folds/<key>/`: `pred_log2` (3-seed mean) and `pred_s0..s2`.

Not included: the per-candidate validation/test score dumps of every MLP hyper-parameter combination (`fits/*.npz`, 4.4 GB); the selection
itself is fully logged in each unit's `hyperparams.csv` (see `../readouts/README.md`).
