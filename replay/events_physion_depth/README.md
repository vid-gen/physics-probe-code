# replay/events_physion_depth

Small-sample / summary replays run from the released files only (CPU, env `diffusion_encoder`).

| script | level | what is recomputed |
|---|---|---|
| `replay_intphys.py` | 1 | IntPhys2 AUROC per law (Table 5) and per head (Table 18) from `predictions/.../intphys/*/oof_predictions.csv` with the released metrics code |
| `replay_ssv2.py` | 1 | SSv2 attention-readout test AUROC (Table 5) from the released probabilities |
| `replay_genesis_future.py` | 1 | Genesis future-state test R2 (Table 5) from the fixed future readouts' predictions |
| `replay_intphys_pca.py` | 1 + 2 | Figures 7-10 variance labels and appendix PCA numbers; PCA refit from the released pooled features |
| `physion/`, `depth/` | 1 (+3 pending GPU) | see the README in each folder |

`replay_errors.csv` collects every replayed cell: `item, level, n_samples, max_abs_err` (difference between replay and the stored
original summary), `metric_paper, metric_replay, status` (exact = equal at printed precision). `*_cells.csv` hold the per-script details.
Level 2 for IntPhys2 / SSv2 readouts is not possible (per-time-step features were deleted); level 3 (re-extract a few clips on GPU)
was not run for IntPhys2 / SSv2.
