# Predictions and per-seed results: interventions

- `pooled/` — pooled-representation deletion / exchange with fixed future readouts (Table 21, Figure 6(a)(b)).
- `native/` — native V-JEPA 2.1-L predictor interventions (Table 22, Figure 6(c)); see `native/README.md`.

## pooled/main/<model>/<scene>_<seed>_<future>/
Genesis main set; model = dinov3_vitl16, vjepa21_vitl, qwen3vl_8b_vis, ltx25_22b, vggt_1b, cosmos25_2b; seeds 91801-91803
(grouped train/val/test partitions); future = future_displacement (mass, friction), future_angle / future_angle_abs (rotation).

| file | content |
|---|---|
| `predictions.npz` | Per test sample: `episode_id`, `group` (base-condition group), `truth` (future target), `baseline` (fixed-head prediction on unedited features), `<tag>_del<alpha>` (prediction after LEACE deletion of edit tag P/S/I/F at alpha 0.25/0.5/0.75/1), `<tag>_donor` (index of the exchange donor within the test set). Tags: P scene parameter, S state, I control (terminal y / sin 2psi), F future target (oracle). |
| `exchange_predictions_recomputed.npz` | Per test sample, full-strength exchange predictions `<tag>_swap1` and the matched exchange-oracle predictions `<tag>_oracle_swap1` (future-target component exchanged with the same donors), plus `truth`, `baseline`, `<tag>_donor`, `episode_id`, `group`. **Recomputed** from the released editors with the released code (the original run stored only aggregate exchange metrics); consistent with `summary.json` (see `replay/interventions_editors/replay_errors.csv`). |
| `summary.json` | Per-seed results of `graded_edits.py`: baseline / oracle future R^2, per edit: baseline readouts (`edited_r2`, `nontarget_r2`, `future_r2`), `deletion` (per alpha: readouts, `future_frac_oracle`, `random_support` and `label_shuffle` control summaries with medians, 2.5/97.5 % quantiles and the fraction of controls at least as damaging), `exchange` (per dose: donor MAE, oracle donor MAE, `future_exchange_frac_oracle`, direction accuracy, non-target change). |
| `perm_global.json` | Global label-permutation control per edit and alpha (medians and quantiles over 100 permutations). |
| `random_controls_summary.json` | `random_controls.py:run_cell` on the same saved coordinates: LEACE and `random_support` (identical to `summary.json`) and `random_full` (PCA16 full-space random, Table 21 "PCA16 full random"). |
| `dose_long.csv`, `random_controls_dose_long.csv` | Long-format versions (edit, variable, kind, alpha, edited_r2, nontarget_r2, future_r2, future_frac_oracle, n, ...). |

Split membership of every sample: `manifests/interventions_editors/genesis_main_intervention_rows.csv`.

## pooled/ (aggregates)
- `seed_mean_table.csv` — three-seed means per (model, scene, future, edit, kind, alpha); kind in baseline / leace /
  random_support / label_shuffle / label_permute_global / irrelevant_matched / exchange; `future_frac_oracle` = deletion
  (or exchange) effect / oracle; `cell_baseline_future_r2` and `interpretable` (>= 0.3) give the eligibility used in Figure 6.
  Table 21 columns: Edited / Non-target / Future = `edited_r2` / `nontarget_r2` / `future_r2` of kind baseline (before) and
  kind leace alpha 1 (after); alpha columns = kind leace; Support random = random_support alpha 1; Global label perm. =
  label_permute_global alpha 1; Within-group shuffle = label_shuffle alpha 1; Ex./oracle = exchange alpha 1.
- `per_seed_long_table.csv` — the per-seed rows behind the means.
- `random_controls_seed_mean_table.csv` — three-seed means of LEACE, support-random and PCA16 full-random controls
  (window `old_window_savedz` = saved PCA16 coordinates); Table 21 "PCA16 full random" = kind random_full, alpha 1,
  column `frac_of_oracle_mean`.
