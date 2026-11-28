# Code: interventions and editors

Code that produced Table 21 (pooled-representation deletion / exchange with fixed future readouts), Table 22 (native
V-JEPA 2.1-L predictor interventions), Figure 6(a)(b)(c) and the corresponding numbers in Section 4 and Appendix F.
Only path parameterisation, module renaming (no logic change) and docstring cleaning were applied; run commands are in
`RUN_COMMANDS.md`.

| path | content |
|---|---|
| `edit_math.py` | NumPy-only multi-target LEACE (`LeaceBasis`, `RankREdit`), frozen ridge readout (`LinearHead`) and norm-matched random perturbations (`random_delta`). This is the file the pooled experiments load dynamically (originally from the Genesis package code folder `physics_extra_interventions_20260918/`); it is now importable directly (`import edit_math` with this folder on `sys.path`) and is loaded by `pooled/edits/fixed_readout_edits.py:_E()` from this location. |
| `pooled/edits/fixed_readout_edits.py` | Base protocol and shared helpers (scenes, labelled rows, donor pairing, swap metrics, oracle fractions, future-head lookup, `edit_math` loader). Its `ensure_extra_heads` creates the `|future angle|` heads. |
| `pooled/edits/graded_edits.py` | Graded LEACE deletion, support-random and within-group-shuffle controls, graded exchange, readouts (Table 21). Writes the editors. |
| `pooled/edits/graded_edits_global_permutation.py` | Global label-permutation control (Table 21 "Global label perm."). |
| `pooled/edits/graded_edits_tables.py` | Seed means / long tables (`collect`, `mean_rows`). |
| `pooled/edits/random_controls.py` | PCA16 full-space and raw-feature-space random controls (`run_cell`). |
| `pooled/edits/run_random_controls_saved_coordinates.py`, `random_controls_tables.py` | Driver and tables for the "PCA16 full random" column (saved PCA16 coordinates). |
| `pooled/edits/run_random_controls_raw_space.py` | Raw-feature-space random control on re-extracted features (not printed in the paper). |
| `pooled/readout/` | Fixed future readout fitting (`run_readout.py`, `gpu_readout.py` = GPU fp64 port of the original `readouts.run_feature`), feature loader (`tfeats.py`), bridge to the original Genesis readout code (`pkgbridge.py`). |
| `pooled/labels/make_labels.py` | Label file `labels_genesis_v1.csv` (shared with the native experiment). |
| `genesis_protocol/` | Original Genesis readout protocol modules loaded by `pkgbridge.pkg()` (`physics_clearcontrast/{readouts,probe_math,common,feature_integrity}.py`, `physics_bl_comparison/{interventions,experiment_common}.py`, `genesis_core/comparison_common.py`, `temporal_capacity/{b_common,mlp_math,mlp_readouts}.py`, `readout_runtime_v1/{f_math,f_statistics}.py`). `physics_bl_comparison/interventions.py` is the original pooled-intervention protocol that the graded edits extend; it is not imported by them (the `random_full` definition was taken from it). Absolute paths of the original machines were replaced by `DATA_ROOT/original_runs/...` / `OUTPUT_ROOT/original_runs/...`; those constants are never used (pkgbridge replaces them by `_Forbidden`). |
| `genesis_data/mass_probe/genesis/data.py` | Genesis manifest / frame-sampling helpers (`load_manifest` is used here). |
| `native/` | Native V-JEPA 2.1-L predictor interventions (see `native/RUN_COMMANDS_native.md`). |
| `decorrelated_supplement/` | Generation code of the Genesis decorrelated supplement (256 videos; mass and friction with terminal speed decorrelated by design). |
| `figures/` | **Reconstructed plotting scripts** for Figure 6 (`make_figure6ab_data.py`, `plot_figure6ab.py`, `plot_figure6c.py`) and the plotted values (`figure6ab_data.csv`, `figure6ab_medians.csv`, `figure6c_data.csv`). The original plotting script was not found; these scripts rebuild the plotted values from the released results and draw an approximate replica. |

Modules and result folders were renamed to descriptive names (logic unchanged); the original run-folder names appear
only in the `source_run_dir` column of `PAPER_RESULTS_MAP.csv`.  The decorrelated-supplement dataset switch value is
`decorrelated`; its sample ids keep the original prefix used in the data package.
The Genesis protocol modules in `genesis_protocol/` are shared with the Genesis readout area; the integrated release may
keep one copy.
