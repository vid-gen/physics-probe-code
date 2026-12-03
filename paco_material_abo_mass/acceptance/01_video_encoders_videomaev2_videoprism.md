# Acceptance: VideoMAEv2 ViT-g and VideoPrism Large, full PACO material pairs

**Verdict: passed.** Read-only review; no result file was modified.
Metric: balanced accuracy = mean of the accuracy on same-material pairs and on different-material pairs (0.5 = chance).
Test sets: seen materials (S1), held-out material combinations (S2, mean of folds 0-2), same-category pairs (S3).
Machine-readable evidence: `machine_checks/videomaev2_vitg/`, `machine_checks/videoprism_large/`
(`auto_acceptance.json`, `old_subset_reproduction_check.json`, `mlp_rerun_check.json`, `old_subset_reproduction_summary/`)
and `../manifests/<model>/dataset/dataset_check.json`.

## 1. Same data as DINOv3 / MAE - passed
* Instances: 41,249 PACO instances minus the 688-instance shared exclusion set = 40,561. Both models' `instances_used.txt`
  (40,561 lines, no duplicates) matches the sorted `<image_id>_<ann_id>` reference list.
* Test pairs (66,222 rows, sorted `split|fold|test_kind|pair_id|a|b|label`) are identical to DINOv3 ViT-L/16 (two independent result
  sets) and MAE ViT-L/16 for all 18 linear prediction files (unified / last layer / layer-wise x cosine / logistic / LDA) and for the MLP
  read-out of every layer (40 layers for VideoMAEv2, 28 for VideoPrism, 6 splits each). 7,535 test instances, as for the references.
* All pairs including train/validation (261,657) also match (`dataset_check.json`: `ALL_EQUAL = true`).
* Pair counts: seen 13,893 / held-out 11,658 / same-category 9,686 (previously 13,885 / 11,653 / 9,680 for VideoMAEv2 and
  13,875 / 11,647 / 9,677 for VideoPrism).

## 2. Pooling fallback - passed
* Instances inside the 40,561 that use the fallback (no cell covered >= 50%; the highest-coverage cell is pooled instead, ties averaged):
  VideoMAEv2 17, VideoPrism 21 (`../manifests/<model>/fallback/fallback_rows.csv`, intersected with `instances_used.txt`).
  All have zero hard cells and positive total coverage; they enter 33 (VideoMAEv2) and 62 (VideoPrism) test pairs.
* Instances whose mask has zero coverage on every cell: 34 per model, all mask-read failures, all inside the shared exclusion set;
  none among the used instances. No NaN/Inf in any layer (`fallback/split_report.json`).

## 3. Old-subset reproduction (fallback off, previous instance list)
| Check | VideoMAEv2 | VideoPrism |
|---|---|---|
| Selected layer new / old | 30 / 30 | 21 / 21 |
| Linear read-outs, max difference of reported metrics | 0 | 0 |
| Linear read-outs, all metrics of the 4 candidate layers | 1.7e-14 | 7.0e-7 (layer 28 only; others <= 1.2e-14) |
| Linear read-outs, per-pair score difference / decision flips | 1.1e-13 / 0 | 9.8e-14 / 0 |
| MLP vs old: score / metric / decision flips | 0 / 0 / 0 (24 units bit-identical) | 1.3e-3 / 2.6e-4 / 1 pair (5 units of layer 28 only) |
| MLP, two re-runs on the same features | 0 | 0 |

The deterministic read-outs meet the 1e-6 gate for both models. The VideoPrism MLP difference does not come from MLP training (re-runs
are identical) but from a tiny numerical difference between the re-extracted last-layer VideoPrism features and the previous
extraction (visible as ~5e-7 in the linear read-outs of that layer only); the MLP amplifies it to 1.3e-3 in score. Accepted with the
rule "linear read-outs <= 1e-6; MLP differences reported, metric difference <= 0.005". (The first explanation given during the run, "GPU
non-determinism of MLP training", was wrong and has been corrected.)

## 4. Read-out protocols and hyper-parameters - passed
All PACO protocols that exist for DINOv3/MAE were run: unified evaluation (validation-selected among 4 candidate layers; cosine,
logistic, LDA, plus the MLP on the selected layer and a 2,000-resample image bootstrap CI), last layer (four read-outs), the 4
candidate layers individually, all layers with validation layer selection (LDA and MLP), and the ">= 4 hard cells" sensitivity table
(LDA only). Linear read-out settings (pair counts per split, 64-d PCA with randomized solver, logistic C grid {0.01, 0.1, 1, 10}) are
identical to DINOv3 and MAE. MLP: 240 (VideoMAEv2) / 168 (VideoPrism) units, each with the same 8 hyper-parameter combinations x
seeds {0, 1, 2} and the same head protocol as DINOv3.

## 5. Artefacts - passed (with notes)
* Linear heads (`../readouts/<model>/paco_{unified,last_layer,layerwise,sensitivity_min4}/heads/`): one head per selected layer with
  6 splits x (cosine threshold, logistic regression, PCA+LDA); thresholds match the hyper-parameter logs to <= 1e-16.
  Only the selected layer's linear head is stored, as in the previous runs.
* MLP weights: all layers x 6 splits x 3 seeds (720 / 504 files). The original run kept a byte-identical second copy under
  `heads/material_mlp`; the release stores one copy (`../readouts/DEDUPLICATED_FILES.csv`).
* Per-pair predictions with labels, scores, decisions, split, fold and test kind: `../predictions/<model>/`.
* Features were deleted only after the checks passed (VideoMAEv2 20 GB, VideoPrism 11 GB); model weights untouched.
* Note: the per-head "replay check" files that earlier runs stored next to each linear head were not produced in this run and cannot be
  produced now because the features are deleted; the level-3 replay in `../replay/` re-extracts a few images instead.

## 6. Supplementary ranking tables - passed
`../summaries/video_encoders_supplement_tables/T1-T4`. Spot checks (table value <- source): VideoMAEv2 seen LDA 0.697 <- 0.69661
(layer 30); VideoPrism last-layer seen MLP 0.809 <- 0.80946; VideoPrism layer-wise LDA (layer 22) 0.776/0.649/0.653 <- 0.77622/
0.64949/0.65279; VideoMAEv2 sensitivity 0.705/0.634/0.616 with 7,966/9,635/6,702 pairs. All T1 rows use the same 13,893/11,658/9,686
test pairs.

## 7. Full vs previous subset (unified evaluation, selected layer unchanged)
| Read-out | VideoMAEv2 seen/held-out/same-cat | VideoPrism seen/held-out/same-cat |
|---|---|---|
| Cosine | +0.0000/-0.0000/+0.0000 | +0.0003/+0.0000/+0.0000 |
| Logistic | -0.0007/+0.0010/+0.0001 | -0.0001/-0.0009/-0.0002 |
| LDA | -0.0007/+0.0022/+0.0001 | +0.0001/-0.0000/-0.0000 |
| MLP | -0.0003/-0.0068/-0.0051 | -0.0008/+0.0066/-0.0001 |

## 8. Open notes
1. The ">= 4 hard cells" sensitivity table keeps the original rule without fallback, so both models drop 115 / 119 further instances
   and their test pairs (9,635/7,966/6,702 and 9,624/7,958/6,692) differ from DINOv3/MAE (9,692/8,012/6,738); these rows are not ranked.
   This table is not used in the paper.
2. In the unified-evaluation supplementary table the MAE MLP column is empty; MAE's selected layer is its last layer, whose MLP result
   (0.758/0.581/0.637) is available from the last-layer table.
