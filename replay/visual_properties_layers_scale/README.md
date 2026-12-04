# Replay: visual object properties, readout type, layers and model size

Before replay, run the experiment workflow in `code/visual_properties_layers_scale/RUN_COMMANDS.md` and provide its generated predictions, features, or summaries at the paths expected by the selected script. Full generated outputs are not bundled with this release. Reference-based comparison scripts also need a local reference prediction set. The numerical results reported below are historical checks of the original experiments; they are not a fresh validation of a downloaded package.

`replay_level1.py` (CPU, numpy / pandas / scipy) aggregates locally generated per-sample predictions and per-layer metrics for
(`--release-root` defaults to the release folder):
* Table 2: ABO mass ridge (random split, category held-out), PACO material LDA (seen, held-out), constant baseline, and from these the
  Rank and Retained columns (rows of the full-PACO supplement enter with their printed scores);
* Table 10: ABO material LDA (seen, held-out, same-category);
* Table 19 and Figure 2: final-block ridge, LDA and MLP readouts. The six full-precision material score pairs give Pearson `r = 0.894` and Spearman `rho = 0.94` in the release figure;
* Figure 3: the mass curves from per-image predictions, plus the release LTX-2.5 curve from 48 full-PACO LDA results on the same 13,893 seen-material test pairs;
* Figures 4 and 11: all 72 model-size points.
Cells whose per-sample predictions were not saved (final-block Genesis ridge, LDA of non-selected blocks) are read from the required per-layer
result files; `replay_spec.json` lists the file and metric of every value.

For the LTX-2.5 material panels, place the full-PACO outputs under `paco_material_abo_mass/predictions/ltx25/` in the release root. Figure 2(b) reads block 48 from `paco_layerwise/metrics_R3_allkeys.csv` and the MLP predictions from `paco_layerwise_mlp/L48_s0.420/S1/predictions.parquet`. Figure 3(b) compares blocks 1 through 48 in the same LDA metrics file with the bundled plotting data.

`replay_cells.csv` lists the expected and recomputed value for each readout. `replay_errors.csv` summarizes the checks by table or figure. Release-figure checks use the plotting inputs in [the figures directory](../../code/visual_properties_layers_scale/figures/).

The original intermediate features were deleted after the runs. A new Level 2 check requires locally regenerated features and reference predictions.
Level 3 (re-extract features and apply the released heads): see [`level3/README.md`](level3/README.md) for commands and recorded results; `replay/REPLAY_ERRORS.md` summarises the original verification records.
