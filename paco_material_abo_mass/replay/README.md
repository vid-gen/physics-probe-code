# Small-sample replay of the full-PACO supplement

Before replay, run the workflows in `paco_material_abo_mass/code/` to generate the required prediction and result files.
Provide those outputs in the layout expected by each script, along with the model inputs, heads, and manifests.
Full generated prediction/result folders are not included as precomputed downloads; reference-based comparisons also
require a local reference prediction set. Run the commands below from the supplement root.

The status values and numerical comparisons below preserve the original experiment verification records.
Results are written to `replay_errors.csv` with columns
`item, level, n_samples, max_abs_err, metric_paper, metric_replay, status, note`.

| Level | What | Script | Historical status |
|---|---|---|---|
| 1 (CPU) | Recompute every reported number from locally generated per-sample predictions with the released metric functions (`balanced_accuracy`, `mae_log2`); compare with the metrics recorded by the run (`max_abs_err`) and with the printed paper value (`metric_paper`, compared after rounding to the printed precision). Also checks that every model's test-pair list equals the DINOv3 ViT-L/16 / MAE ViT-L/16 list. | `replay_level1.py` | done: 174 rows; every recorded metric reproduced (max abs. error 2.2e-16); 22 of 23 paper comparisons match directly and the remaining one (LTX-2.5 material Retained) matches when computed from the printed scores; test pairs identical to DINOv3/MAE for 11/11 prediction sets |
| 2 (CPU) | Re-predict from stored features with the released heads | - | not possible: all intermediate features were deleted after acceptance (see the main package's deleted-materials list) |
| 3 (GPU) | Re-extract VideoMAEv2 ViT-g features for 12 PACO images (8 of them contain fallback instances) with the released extraction code (fallback switch on), re-score every test pair in the local reference set whose two instances lie in these images with the released linear heads (cosine / logistic / LDA, all 6 splits), compare scores and decisions with local reference predictions | `replay_level3_videomae.sh` (sbatch, 1 GPU) -> `replay_level3_compare.py` | see the level-3 rows of `replay_errors.csv` (`pending_GPU` = not run yet) |

Note on the "Retained" column of the paper's visual-property table: it is the ratio of the baseline-relative gains,
(held-out - 0.5) / (seen - 0.5) for material and (baseline - MAE) category-held-out / random-split for mass. The printed values are
reproduced when the ratio is computed from the printed 3-decimal scores; for LTX-2.5 material the unrounded scores give 0.648 instead of
the printed 0.67 (0.533 and 0.522 are close to chance, so rounding matters). Both comparisons are recorded in the original verification table.

Commands (after generating the required inputs):
```bash
python replay/replay_level1.py
SUPP_ROOT=$PWD DATA_ROOT=... MODEL_ROOT=... OUTPUT_ROOT=... sbatch replay/replay_level3_videomae.sh
```
