# Native V-JEPA 2.1-L predictor interventions: editors

Editors used for the native-predictor interventions (paper Table 22, Figure 6(c), and the native-predictor numbers in Section 4 and Appendix F).
Edits are applied to the **context tokens** of V-JEPA 2.1 ViT-L before its **frozen native predictor**; effects are read with
**fixed readout heads** (released in `readouts/interventions_editors/native_vjepa21/`).

## Files
| path | content |
|---|---|
| `erasers/<scene>_<seed>/<variable>.npz` | Class-specific rank-1 token LEACE maps actually used for the paper (apply rule `clsleace`). Keys: `obj_mean, obj_a, obj_b` (object-token map), `bg_mean, bg_a, bg_b` (background-token map), `obj_cov_ratio_after`, `bg_cov_ratio_after` (token cross-covariance after/before erasure, ~1e-10), `dev_episode_id` (videos whose tokens were used), `var`, `scene`, `seed`, `n_dev_videos`. |
| `predictor_config.json` | Frozen encoder/predictor call: checkpoint, constructor arguments, 64-frame clip layout (32 context + 32 future frames), context/future token masks, tubelets, precision, object/background token split, pooling variants. |
| `native_configs.json` | Scenes and edited variables, splits, edit formulas and strengths, donor pairing, oracle definitions, control definitions and iteration counts, readout definitions. |
| `selection/apply_rule_selection.json` | Pre-registered selection of the eraser application rule (candidates objonly / covw / clscenter / clsleace; chosen clsleace) with every check value. Candidate erasers are not released; their seed-91801 evaluation rows are in `predictions/interventions_editors/native/summary_tables/native_seedmean.csv` (`weights = cand-*`). |

Scenes: `friction` and `rotation` = Genesis main controlled set; `friction_decorrelated` = friction subset of the Genesis decorrelated supplement
(friction coefficient and terminal speed sampled independently; called `friction_p14` inside the code).
Seeds 91801/91802/91803 = the three grouped train/val/test partitions. Variables per scene: see `native_configs.json`.

## Edit definitions (space: V-JEPA 2.1-L context tokens, 9216 tokens x 1024 dims per video)
For a context token x of a test video with object coverage cov (fraction of object-mask pixels in its 2x16x16 tubelet):
```
c(x) = ((x - obj_mean) @ obj_a) * obj_b    if cov > 0
c(x) = ((x - bg_mean)  @ bg_a)  * bg_b     if cov == 0
deletion  (strength s): x' = x - s * c(x)
exchange  (strength s): x' = x + s * (c(x_donor) - c(x))        same token index in the donor video
```
Strengths s in {0, 0.25, 0.5, 0.75, 1}; Table 22 uses s = 1. The edited tokens (float32) are passed to the frozen predictor
(`predictor(z', [context_mask], [future_mask], mask_index=1)`); the predicted future tokens are pooled and read by the fixed future head.
The edited context tokens themselves are pooled and read by the fixed context heads (own and non-target readouts).

- **Donor pairing** (exchange): inside each test group of 4 videos, sort by the edited variable; pair lowest with highest and 2nd with 3rd.
  The realised donor index of every test video is stored in `predictions/interventions_editors/native/runs/<scene>_<seed>/<variable>/preds.npz` (`donor`).
- **Deletion oracle**: the same pathway with the eraser of the future target itself (`future_displacement`, `future_angle`, `future_angle_abs` files).
  Deletion/oracle = (R2_base - R2_edit) / (R2_base - R2_oracle), computed per seed, then averaged.
- **Exchange oracle**: exchange of the future-target component with the oracle run's donors; Ex. slope/oracle = slope(variable) / slope(oracle) per seed.
- **Controls** (param/state variables, strength 1; not printed in Table 22): norm-matched random directions in R^1024, in the token-covariance support,
  and in its top-16 principal directions; LEACE refitted on within-group and on global label permutations (100 draws for seed 91801, 30 for 91802/91803).
  Per-dose controls (10 random + 1 shuffled-label draw per strength) were run separately. Definitions in `native_configs.json`.

## How to reproduce
1. CPU, from released files only: `python replay/interventions_editors/native/replay_native_level1.py` recomputes all 100 Table 22 cells, the
   Figure 6(c) values and the native prose numbers from the released per-sample predictions; `replay_native_level2.py` re-applies the released
   fixed heads to the released pooled features. Both match (see `replay/interventions_editors/native/replay_errors_native.csv`).
2. GPU, full pipeline: the context tokens were deleted after the run. Re-extract them and re-run the edits with
   `code/interventions_editors/native/` (commands in `code/interventions_editors/native/RUN_COMMANDS_native.md`). `save_erasers.py` refits these
   erasers deterministically from the re-extracted tokens; `edit.py --apply clsleace --out-root edits_main` runs every condition.

## Which readout evaluates which edit
| paper column | readout | file |
|---|---|---|
| Own / Non-target context R2 | fixed context head on pooled edited context tokens | `readouts/.../heads/<scene>_<seed>/ctx__<variable>.npz` |
| Predicted future R2, Deletion/oracle, Exchange slope, Ex. slope/oracle, Ex. direction accuracy | fixed future head on pooled predicted future tokens | `future__future_displacement.npz` (friction scenes), `future__future_angle.npz` (rotation, signed) |
| Appendix oracle context readouts (0.915 -> 0.237 etc.) | context head of the future target after the oracle deletion | `ctx__future_displacement.npz`, `ctx__future_angle.npz` |
