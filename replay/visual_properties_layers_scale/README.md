# Replay: visual object properties, readout type, layers and model size

`replay_level1.py` (CPU, numpy / pandas / scipy) recomputes, from the released per-sample predictions only
(`--release-root` defaults to the release folder):
* Table 2: ABO mass ridge (random split, category held-out), PACO material LDA (seen, held-out), constant baseline, and from these the
  Rank and Retained columns (rows of the full-PACO supplement enter with their printed scores);
* Table 10: ABO material LDA (seen, held-out, same-category);
* Table 20 and Figure 2: final-block ridge / LDA / MLP readouts and the Pearson / Spearman values of the four panels;
* Figure 3: the mass curves of every layer from per-image predictions;
* Figures 4 and 11: all 72 model-size points.
Cells whose per-sample predictions were not saved (final-block Genesis ridge, LDA of non-selected blocks) are read from the released per-layer
result files; `replay_spec.json` lists the file and metric of every value.

Outputs: `replay_cells.csv` (every value: printed value, value recomputed from the original run files, replayed value, error) and
`replay_errors.csv` (summary). Result of the run in the release folder: all groups pass; maximum difference to the values recomputed from the
original files 0 (6.7e-16 for the layer-wise mass curves); every printed value is reproduced at printed precision.

Level 2 (re-predict from saved features): not possible, the intermediate features were deleted after the runs.
Level 3 (re-extract features and apply the released heads): see [`level3/README.md`](level3/README.md) for commands and recorded results; `../REPLAY_ERRORS.md` gives the current release summary.
