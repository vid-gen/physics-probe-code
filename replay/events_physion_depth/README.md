# replay/events_physion_depth

Before replay, run the experiment workflow in `code/events_physion_depth/RUN_COMMANDS.md` and provide its generated predictions, features, or summaries at the paths expected by the selected script. Full generated outputs are not bundled with this release. Reference-based comparison scripts also need a local reference prediction set. The numerical results reported below are historical checks of the original experiments; they are not a fresh validation of a downloaded package.

Small-sample and summary replay scripts use the generated files described below (CPU, env `diffusion_encoder`).

| script | level | what is recomputed |
|---|---|---|
| `replay_intphys.py` | 1 | IntPhys2 AUROC per law (Table 5) and per head (Table 17) from `predictions/.../intphys/*/oof_predictions.csv` with the released metrics code |
| `replay_ssv2.py` | 1 | SSv2 attention-readout test AUROC (Table 5) from locally generated probabilities |
| `replay_genesis_future.py` | 1 | Genesis future-state test R2 (Table 5) from the fixed future readouts' predictions |
| `replay_intphys_pca.py` | 1 + 2 | Figures 7-10 variance labels and appendix PCA numbers; PCA refit from locally generated pooled features |
| `physion/`, `depth/` | 1 (+3 pending GPU) | see the README in each folder |

`replay_errors.csv` collects every replayed cell: `item, level, n_samples, max_abs_err` (difference between replay and the stored
original summary), `metric_paper, metric_replay, status` (exact = equal at printed precision). `*_cells.csv` hold the per-script details.
The original per-time-step features for IntPhys2 / SSv2 were deleted. A new Level 2 check requires regenerated features and reference predictions.
The original verification record did not include a Level 3 check (re-extract a few clips on GPU) for IntPhys2 / SSv2.
