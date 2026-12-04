# Replay: visual object properties, readout type, layers and model size

Before replay, run the experiment workflow in `code/visual_properties_layers_scale/RUN_COMMANDS.md` and provide its generated predictions, features, or summaries at the paths expected by the selected script. Full generated outputs are not bundled with this release. Reference-based comparison scripts also need a local reference prediction set. The numerical results reported below are historical checks of the original experiments; they are not a fresh validation of a downloaded package.

`replay_level1.py` (CPU, numpy / pandas / scipy) aggregates locally generated per-sample predictions and per-layer metrics for
(`--release-root` defaults to the release folder):
* Table 2: ABO mass ridge (random split, category held-out), PACO material LDA (seen, held-out), constant baseline, and from these the
  Rank and Retained columns (rows of the full-PACO supplement enter with their printed scores);
* Table 10: ABO material LDA (seen, held-out, same-category);
* Table 20 and Figure 2: final-block ridge / LDA / MLP readouts and the Pearson / Spearman values of the four panels;
* Figure 3: the mass curves of every layer from per-image predictions;
* Figures 4 and 11: all 72 model-size points.
Cells whose per-sample predictions were not saved (final-block Genesis ridge, LDA of non-selected blocks) are read from the required per-layer
result files; `replay_spec.json` lists the file and metric of every value.

Outputs: `replay_cells.csv` (every value: printed value, value recomputed from the original run files, replayed value, error) and
`replay_errors.csv` (summary). Historical result using the original run outputs: all groups pass; maximum difference to the values recomputed from the
original files 0 (6.7e-16 for the layer-wise mass curves); every printed value is reproduced at printed precision.

The original intermediate features were deleted after the runs. A new Level 2 check requires locally regenerated features and reference predictions.
Level 3 (re-extract features and apply the released heads): see [`level3/README.md`](level3/README.md) for commands and recorded results; `replay/REPLAY_ERRORS.md` summarises the original verification records.
