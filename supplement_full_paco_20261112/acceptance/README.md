# Acceptance records of the full-PACO supplementary run

Every model of this run was checked by an independent reviewer (read-only re-computation, no GPU) before its
intermediate features were deleted. The four records below are English rewrites of those reviews; the machine-readable
check outputs that the reviews cite are in `machine_checks/<model>/`.

| File | Scope | Verdict |
|---|---|---|
| `01_video_encoders_videomaev2_videoprism.md` | VideoMAEv2 ViT-g and VideoPrism Large, PACO material pairs | passed |
| `02_ltx25_paco_material_and_abo_mass.md` | LTX-2.5 (22B video generator, video branch only), PACO material pairs and ABO mass | passed |
| `03_minimax_h3_paco_material.md` | MiniMax-H3 (video generator), PACO material pairs | passed |
| `04_run_summary_and_conventions.md` | Run-level summary, data volume, reproduction policy, open notes | - |

## Acceptance conventions (apply to all four records)
* **Same data as DINOv3 ViT-L/16 and MAE ViT-L/16.** Instance list, all train/validation/test pair lists and the per-readout
  test-pair lists were compared with the lists of the two reference models.
  Each model must match exactly. The only allowed change to the original pipeline is the pooling fallback for instances that have no
  feature cell covered by at least 50% of the mask (see `../README.md`).
* **Old-subset reproduction before the full run.** With the fallback switched off and each model's previous instance list,
  every previously reported number had to be reproduced. For the deterministic linear read-outs (cosine similarity, logistic
  regression, PCA+LDA, ridge regression) the tolerance is an absolute difference of at most 1e-6 on every reported metric, identical
  selected layer / noise level, and identical per-pair binary decisions.
* **AUROC is reported, not gated, for the linear read-outs.** AUROC (area under the ROC curve) is not printed in any result table
  and is not used for layer selection (selection uses validation balanced accuracy). The test scores contain many pairs whose
  scores are equal up to ~1e-13; floating-point accumulation differences of that size flip the order of such near-ties and move
  AUROC by up to ~3e-4 while every per-pair decision stays identical. A previous run that had been accepted as bit-identical shows the
  same effect (AUROC difference 1.6e-4). AUROC differences are therefore recorded but do not fail the check.
  The MLP read-outs select hyper-parameters with validation AUROC, so for them AUROC is part of the gate.
* **MLP read-outs.** The MLP training itself is deterministic (two re-runs on the same features differ by exactly 0). Differences are
  only allowed when the re-extracted features differ numerically from the old ones; such differences are reported with their size.
