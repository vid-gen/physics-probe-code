# Replay: interventions and editors

Run from anywhere (CPU only, `diffusion_encoder` environment; paths are relative to the release root).

| script | level | what it checks |
|---|---|---|
| `replay_pooled_level1.py` | 1 | Recomputes all 810 cells of Table 21 from the released per-seed results with the released aggregation code; writes `replay_table21_level1.csv` (paper value, unrounded and rounded replay, exact/rounding/mismatch per cell); also checks the recomputed per-sample exchange predictions against the per-seed summaries. Printed values: `paper_values_table21.csv`. |
| `replay_pooled_level2.py --out <tmp> [--write-exchange]` | 2 | Re-runs the unchanged experiment code (graded edits, global permutation, PCA16 full-space random) on the released editors (`leace.npz:z_pca16`) and fixed heads, and compares every numeric field with the released per-seed results (`replay_level2_<tag>.csv`). With `--write-exchange` it writes the per-sample exchange predictions released in `predictions/interventions_editors/pooled/`. About 3 minutes on 2 CPU threads. |
| `native/` | 1-2 | Native V-JEPA 2.1-L predictor experiment (Table 22, Figure 6(c)); see `native/README.md`. |

Summary of errors: `replay_errors.csv` (pooled rows first, native rows prefixed `[native]`).
Result: Table 21 810/810 cells exact; Level 2 bitwise identical for all 72 pooled result folders; native Table 22 100/100
cells equal after rounding (max unrounded difference 5e-4), native Level 2 max difference 4.4e-15.
Level 3 (re-extracting layer / token features on GPU) was not run because the features were deleted; commands are in
`code/interventions_editors/RUN_COMMANDS.md` and `code/interventions_editors/native/RUN_COMMANDS_native.md`.
