# Manifests: samples, splits, pair lists and fallback records

All instance identifiers are `<image_id>_<ann_id>` of PACO (COCO image id, PACO annotation id). No image, mask or video file is included.

## The common PACO instance and pair set (identical for all four models and for DINOv3 ViT-L/16 / MAE ViT-L/16)
| File | Content |
|---|---|
| `probe_repo_data/manifests/material_pair_paco.parquet` | PACO experiment manifest, 41,249 object/part instances with material label, split (`split_s1`), held-out-material fold (`fold_s2`), bounding box, relative image/mask path (`/legacy_project_root/data/PACO/...` = `${DATA_ROOT}/data/PACO/...`) |
| [material_invalid_union_v2.json](../../code/visual_properties_layers_scale/probe_repo/data/manifests/material_invalid_union_v2.json) | shared exclusion set: 688 instances dropped for every model (mask-read failures and instances invalid on the eligible models' grids), with reasons |
| [material_invalid_union_v2_valid4.json](../../code/visual_properties_layers_scale/probe_repo/data/manifests/material_invalid_union_v2_valid4.json) | exclusion set of the ">= 4 hard cells" sensitivity table (7,306 instances; not used in the paper) |
| `canon/features/material_pair/paco/vitl16/index.parquet` | canonical instance order (row order of every feature store and read-out) |
| `paco_common/reference_lists_main/` | lists taken from the DINOv3 ViT-L/16 / MAE ViT-L/16 results: `instances_kept.txt` (40,561 = 41,249 - 688), `instances_used.txt` (37,158 instances used in pairs or R3 training), `pairs_all.tsv` (261,657 train/validation/test pairs: split, subset, instance a, instance b, label) |
| `paco_common/reference_lists_sensitivity_min4/` | same for the sensitivity table |
| `paco_common/reference_coverage_dinov3_vitl16/` | mask coverage of every instance on the DINOv3 ViT-L/16 grid (512 input, 32x32) |

Per-model evidence that each model used exactly these lists:
* `videomaev2_vitg/dataset/`, `videoprism_large/dataset/`: `instances_used.txt` (40,561 lines, identical to `instances_kept.txt` above),
  `dataset_check.json` (`ALL_EQUAL = true`).
* `ltx25/paco_instances_used_40561.csv` (reconstructed from the fallback table minus the exclusion set;
  matches the DINOv3/MAE instance set).
* `minimax_h3/lists_main/` (written by the read-out itself; lists match `paco_common/reference_lists_main/`), and
  `minimax_h3/lists_sensitivity_min4/` (original rule; differs from the reference by design).
Test pairs per test set: seen materials 13,893; held-out material combinations 3,889 + 3,900 + 3,869 = 11,658 (folds 0-2; fold 3 has no
balanced held-out pairs); same-category 9,686.

## Pooling fallback records (which instances used the fallback and which cell(s) were pooled)
| Model | Grid (input side) | File | Fallback instances (all / among the 40,561 used) |
|---|---|---|---|
| VideoMAEv2 ViT-g | 32x32 (448) | `videomaev2_vitg/fallback/fallback_cells.csv` (+ `fallback_rows.csv`, `zero_cover_rows.csv`, `split_report.json`) | 532 / 17 |
| VideoPrism Large | 32x32 (576) | `videoprism_large/fallback/fallback_cells.csv` (+ same) | 558 / 21 |
| LTX-2.5 | 16x16 (512) | `ltx25/fallback_cells/fallback_cells.csv`; per-run flags `ltx25/fallback_unified/`, `ltx25/fallback_layerwise/` | 9,938 / 9,287 |
| MiniMax-H3 | 16x16 (512) | `minimax_h3/fallback_cells/fallback_cells.csv`; coverage table `minimax_h3/coverage/paco_h3_cover_info.parquet` | 9,938 / 9,287 |
`fallback_cells.csv` columns: `image_id, ann_id, n_hard` (cells with coverage >= 0.5; always 0 here), `max_cover`, `n_tied_cells`,
`fallback_cells_row_col` (`row,col` of every pooled cell on the letterboxed square grid, `;`-separated when tied - tied cells are averaged),
`side, grid, in_shared_exclusion_set` (instances in the exclusion set are never used). The file was produced after the run from the masks
alone with `tools/fallback_cells.py` (the released mask geometry and coverage function); its `max_cover` and `n_tied_cells` agree exactly
with the coverage tables written during the run (`coverage/`). Instances inside the used set: ties 3 / 4 / 98 / 98; best-cell coverage
0.43-0.50 (video encoders) and 0.149-0.499, median 0.389 (LTX-2.5, MiniMax-H3). No used instance has zero coverage on every cell.

## ABO mass (LTX-2.5)
* `probe_repo_data/manifests/abo_mass136.parquet` - ABO mass manifest (2,145 rows, 2,049 valid; split train 1,627 / validation 206 /
  test 216; 50 product types). `ltx25/abo_mass_samples_and_splits.csv` is a flat copy of the identifying columns.
* `ltx25/abo_mass_test_samples.csv` - the evaluated test samples: 216 random-split test images and 2,045 images of the 49
  leave-one-category-out folds (`condition` = held-out category), identical to DINOv3/MAE.
* `ltx25/coverage/mass_ltx_coverage.parquet` - every image has positive mask coverage on the 8x8 grid (256 input); no fallback is needed
  for mass (coverage-weighted pooling).

## Notes on sanitisation
Absolute paths were rewritten: `/legacy_project_root/...` in the manifests (the code maps this prefix to `${DATA_ROOT}`; see
`code/shared/src/mass_probe/paths.py`), `<DATA_ROOT>`, `<OUTPUT_ROOT>`, `<MODEL_ROOT>` in json/csv/parquet records. The canonical index retains its instance order. Three free-text note fields of the exclusion-set json were translated to English; the instance content is
unchanged.
