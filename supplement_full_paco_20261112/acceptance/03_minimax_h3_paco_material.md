# Acceptance: MiniMax-H3 (video generator), full PACO material pairs

**Verdict: passed.** Read-only review; no result file was modified. The reviewer compared directly against DINOv3 ViT-L/16 and
MAE ViT-L/16 result files, not against lists produced by the run itself. Machine-readable evidence: `machine_checks/minimax_h3/`
(`lists_check_main.json`, `compare_old_main.json`, `compare_old_valid4.json`) and the sample lists in `../manifests/minimax_h3/lists_main/`.

## 1. Same data as DINOv3 / MAE for every read-out - passed
* Reference: DINOv3 and MAE cosine / logistic / LDA test predictions, 66,222 rows each
  (seen 13,893 / held-out 3,889 + 3,900 + 3,869 = 11,658 / same-category 9,686).
* MiniMax-H3: unified evaluation (layer 40, noise 0.42) x 3 read-outs, last layer (layer 50) x 3, layer-wise selected (layer 34) x 3,
  MLP layers 1-50 x 6 splits: 59/59 groups identical to the reference (rows, counts, and instance set of 7,535).
* Read-outs without per-pair files (all 20 unified candidates, all 50 layer-wise LDA keys) were checked through pair / image / drop counts
  in the metric tables: all identical to DINOv3.
* No instance was dropped beyond the shared exclusion set (34 own-invalid instances, all inside it). Instance list 40,561
  entries, instances entering pairs 37,158, all pairs 261,657, equal to the reference lists.
* Exception (by design): the ">= 4 hard cells" sensitivity table keeps the original rule (2,001/1,524/1,511 test pairs; 14,865 of
  33,943 instances qualify). Not used in the paper.

## 2. Pooling fallback - passed
Among the 40,561 instances: 31,274 valid under the original rule and 9,287 use the fallback (exactly the instances the previous run
dropped); 8,620 of them enter pairs; 72.6% are object parts; best-cell coverage median 0.389 (0.149-0.499); 98 with tied best cells.
The 34 zero-coverage instances are the 34 mask-read failures, all in the shared exclusion set. In the stored features every key has
exactly 34 all-zero rows (the fallback instances received non-zero features).

## 3. Old-subset reproduction - passed
Compared with the previous MiniMax-H3 results:
| Item | Main table (31,274 instances) | Sensitivity table (14,865 instances) |
|---|---|---|
| Selected layer / noise | 40 / 0.42 = previous | 40 / 0.255 = previous |
| Summary values | max difference 0 | 0 |
| Metric tables (non-AUROC columns) | 1.9e-14 (20 candidates 2.0e-14) | 6.2e-15 (1.6e-14) |
| Per-pair predictions | 119,049 pairs, 0 decision flips, score difference 4.8e-14 | 9,594 pairs, 0 flips, 4.0e-14 |
| Test AUROC difference (reported only) | 5.2e-5; candidates 1.9e-4 | 7.8e-5; 1.6e-4 |
| Validation AUROC difference (reported only) | 8.6e-7; candidates 1.22e-6 | 0 |
The previous features had been deleted, so this reproduction re-extracted them; it reproduces the old numbers to ~1e-14.

## 4. Read-out protocols and hyper-parameters - passed
Unified evaluation (5 layers x 4 noise levels = 20 candidates; selected layer 40, noise 0.42; held-out LDA 95% CI [0.595, 0.631]);
MLP on the selected layer; last layer (four read-outs); fixed layers 10/20/30/40/50; all 50 layers with validation selection (LDA and
MLP); sensitivity table. Linear settings identical to DINOv3 and MAE. MLP: 300 units (50 layers x 6 splits), each with the same 8
hyper-parameter combinations x seeds {0, 1, 2}, training-pair counts and head protocol as DINOv3; 3 seed weights stored per unit.

## 5. Artefacts - passed
Linear heads for the unified, last-layer, layer-wise and sensitivity read-outs (~18 MB each); 900 MLP weight files in
`../readouts/minimax_h3/paco_layerwise_mlp/<layer>/<split>/weights/`; 305 prediction files with labels; instance and pair lists. Features deleted after the automatic acceptance; model weights (130 GB snapshot) untouched.

## 6. Supplementary tables - passed (spot checks)
Unified held-out cosine / logistic / LDA 0.524 / 0.538 / 0.613; seen LDA 0.641; same-category LDA 0.578. Independent re-ranking of 24
models with identical pair sets: MiniMax-H3 ranks 18/24 on held-out LDA. MLP: selected layer 0.721/0.593/0.614; last layer
0.674/0.573/0.585; layer-wise MLP (layer 35) 0.724/0.588/0.607.

## 7. Full set vs previous subset (unified evaluation, layer 40, noise 0.42)
| Read-out | Seen old -> new | Held-out old -> new | Same-category old -> new |
|---|---|---|---|
| Cosine | 0.5286 -> 0.5172 | 0.5369 -> 0.5240 | 0.5471 -> 0.5271 |
| Logistic | 0.5703 -> 0.5739 | 0.5355 -> 0.5376 | 0.5918 -> 0.5689 |
| LDA | 0.6575 -> 0.6407 | 0.6128 -> 0.6131 | 0.5942 -> 0.5778 |
Split by pair type (LDA): pairs of previously used instances only 0.647 / 0.609 / 0.588; pairs containing a fallback instance
0.632 / 0.619 / 0.562 - the added instances (mostly small parts) lower seen and same-category accuracy slightly.

## 8. Notes (non-blocking)
1. Validation AUROC of the 20-candidate table differs by 1.22e-6 (> 1e-6); AUROC is not gated (see `README.md`).
2. MLP weights are stored under each unit's `weights/` folder, not under `heads/`; linear heads of unselected keys were not stored
   (same as DINOv3/MAE).
3. Fixed-layer MLPs were run only at the selected noise level 0.42.
