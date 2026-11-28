# Acceptance: LTX-2.5 (video branch), full PACO material pairs and ABO mass

**Verdict: passed** (six non-blocking notes in section 8). Read-only review; no result file was modified.
Machine-readable evidence: `machine_checks/ltx25/` (`compare/*.json` - 13 comparisons, all `PASS = true`; `ALL_OK.txt`;
`audit_paco.json`, `audit_hparams.json` - the reviewer's own re-computation).

## 0. Queue status
55 LTX-2.5 tasks finished, none failed or pending; no traceback in any task log. Four early "dependency failed" entries came from an
over-strict AUROC gate (see the AUROC convention in `README.md`); the comparison was corrected and the tasks re-run successfully.

## 1. PACO material on the full common instance set - passed
* 41,249 instances; shared exclusion set 688; 40,561 used. The sorted instance
  list matches DINOv3 ViT-L/16 and MAE ViT-L/16 (re-derived independently from the fallback table minus the
  exclusion set; the explicit list is `../manifests/ltx25/paco_instances_used_40561.csv`).
* Fallback instances inside the 40,561: exactly 9,287 (the summary file's 9,938 counts the full 41,249-instance manifest, of which 651
  are excluded anyway). Fallback cell coverage 0.149-0.499 (median 0.389); 98 instances have tied best cells (averaged).
* 34 instances remain invalid: all mask-size errors, all inside the shared exclusion set; no instance with zero coverage on every cell.
* Train/validation pair counts identical to the DINOv3 read-out logs (S1 42,760/6,911; S2_f0 19,268/3,817; S2_f1 19,233/3,823;
  S2_f2 19,411/3,863; S2_f3 19,324/3,831; S3 19,336/3,834).
* Test pairs, compared per (split, fold, test kind) group against DINOv3 ViT-L/16 (13 groups per read-out):
  | Checked object | Groups | Mismatches |
  |---|---|---|
  | Reference self-checks (DINOv3 and MAE, linear and MLP, layer-wise) | 156 | 0 |
  | LTX-2.5 unified evaluation, cosine / logistic / LDA (layer 48) | 39 | 0 |
  | LTX-2.5 MLP on the unified-selected layer (6 splits) | 13 | 0 |
  | LTX-2.5 layer-wise linear read-outs (selected layer) | 39 | 0 |
  | LTX-2.5 layer-wise MLP, all 48 layers | 624 | 0 |
  Seen 13,893; held-out 3,889 + 3,900 + 3,869 = 11,658; same-category 9,686; 66,222 test pairs and 7,535 test instances, equal to the references.
* Exception (by design): the ">= 4 hard cells" sensitivity table keeps the original rule; LTX-2.5 uses its own smaller pair set there
  (9,594 pairs / 14,865 instances vs 46,441 / 33,943 for DINOv3/MAE) and is not ranked. Not used in the paper.

## 2. ABO mass - passed
* Manifest `abo_mass136.parquet`: 2,049 valid images; train/validation/test 1,627/206/216. Test samples (216 random-split + 2,045 in the
  49 leave-one-category-out folds) match across LTX-2.5, DINOv3 ViT-L/16 and MAE ViT-L/16, with and without labels.
* All 2,049 images have positive mask coverage on the LTX-2.5 grid; no fallback needed (mass pooling is coverage-weighted).

## 3. Old-subset reproduction (fallback off)
| Item | Result |
|---|---|
| PACO unified linear read-outs | same selection (layer 29, noise 0.42); balanced accuracy difference 0; thresholds <= 1.1e-13; 119,049 per-pair decisions identical, score difference 1.8e-13; AUROC difference up to 2.2e-4 (reported only) |
| PACO layer-wise linear read-outs (48 layers) | same selection (layer 32); difference 0; decisions identical; AUROC up to 2.8e-4 (reported only) |
| PACO sensitivity table | difference 0 / thresholds 1.4e-14; decisions identical |
| PACO MLP on the selected layer (6 splits) | all metrics including AUROC: difference 0 |
| PACO layer-wise MLP (layers 29 and 31 checked) | difference 0 |
| ABO unified ridge | same selection (layer 29, noise 0.42); 2.2e-14; per-image predictions 2.5e-11 |
| ABO MLP (10-shard fold ensemble, layer 29) | difference 0 |
| ABO layer-wise ridge (48 layers, incl. held-out categories) | same selection (layer 30); 3.3e-14 |
| ABO layer-wise MLP | 50 items, difference 0 (all hyper-parameter combinations checked) |

## 4. Read-out protocols and hyper-parameters - passed
Unified evaluation (5 layers x 4 noise levels for PACO, plus noise 0.671 for ABO; selection on validation only), MLP on the selected
layer, layer-wise (linear + MLP), last layer (= layer 48 of the layer-wise run), sensitivity table. Linear settings (pair counts,
25,762 LDA training instances, 64-d PCA, logistic C grid [0.01, 0.1, 1, 10]) identical to DINOv3 and MAE. Material MLP: 49 units
(1 unified + 48 layer-wise) x 6 splits with the same sample sets, sizes, head protocol and 8 x 3 hyper-parameter/seed grid as DINOv3.
Mass ridge: same backend, standardisation, alpha grid 1e-6...1e6 and tie rule as DINOv3/MAE; mass MLP: same 10 combinations.
The layer-wise PACO run uses the noise level selected by the full unified evaluation (0.420), unchanged from before.

## 5. Artefacts
Linear heads for every protocol (`../readouts/ltx25/*/heads*`), material MLP weights in every unit's `weights/` folder (layer-wise 288,
unified 6 files; 3 seeds of the selected combination each), mass MLP heads (`.pt`, with scaler mean/scale and seeds), per-sample
predictions for every read-out (with labels). Features (277 GB, 1,728 files) were deleted after `ALL_OK`; model weights untouched.

## 6. Supplementary tables - passed (spot checks)
PACO unified LDA held-out 0.521521 = mean of the three held-out folds in `metrics.csv`; LTX-2.5 ranks 24/24 on the shared pair set;
MLP ranking row 0.622332/0.551731/0.550469; mass ranking row 1.212821 / 1.941575.

## 7. Full set vs previous subset (balanced accuracy seen / held-out / same-category)
| Read-out | Previous (31,274 instances) | Full (40,561) | Held-out change |
|---|---|---|---|
| Unified LDA (previous layer 29, now layer 48; noise 0.42) | .5426/.5182/.5305 | .5332/.5215/.5330 | +0.0033 |
| Unified logistic | .5845/.5402/.5776 | .5219/.5032/.5131 | -0.0370 |
| Unified cosine | .5127/.5254/.5235 | .5058/.5138/.5188 | -0.0117 |
| MLP on the selected layer (29 -> 48) | .7473/.6084/.6439 | .6223/.5517/.5505 | -0.0567 |
| reference: full-set MLP on layer 29 | - | .7405/.6064/.6270 | -0.0020 (same layer) |
| Layer-wise LDA (32 -> 46) | .5499/.5188/.5336 | .5517/.5184/.5323 | -0.0004 |
| Layer-wise MLP (layer 31) | .7577/.6128/.6483 | .7535/.6052/.6376 | -0.0076 |
ABO mass (log2-mass MAE random split / held-out categories) is identical to the previous run (<= 3.3e-14): unified ridge 1.2128/1.9416;
MLP 0.8229/1.8117; layer-wise ridge (layer 30) 1.1913/1.8323; layer-wise MLP (layer 30) 0.7996/1.7614; last-layer ridge 1.5768/2.2367,
last-layer MLP 1.1097 (random split only).

## 8. Notes (non-blocking)
1. The drop of the "MLP on the unified-selected layer" row is caused by the rule-driven layer change (29 -> 48), not by an error.
2. The 40,561-instance list was not stored as a separate file by the run; it is reconstructed deterministically (`../manifests/ltx25/`).
3. Material MLP weights are stored in each unit's `weights/` folder rather than under `heads/` (same layout as earlier layer-wise runs);
   the release includes all of them.
4. The 9,938 in the fallback summary counts the full manifest; 9,287 within the used instances.
5. The held-out-category test of the last-layer mass MLP was never run (layer-wise mass MLPs run held-out categories only for the best
   and the anchor layer), as before.
6. A stale note in `compare/lw_mass_mlp.json` mentions dropout-related differences of 0.003-0.008; the actual difference is 0.
