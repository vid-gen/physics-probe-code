# Replay: observation controls (Figure 5, Table 19)

Before replay, run the experiment workflow in `code/observation_controls/RUN_COMMANDS.md` and provide its generated predictions, features, or summaries at the paths expected by the selected script. Full generated outputs are not bundled with this release. Reference-based comparison scripts also need a local reference prediction set. The numerical results reported below are historical checks of the original experiments; they are not a fresh validation of a downloaded package. For a runnable CPU example using the two bundled files under `examples/data/observation_controls/`, run `python examples/replay_observation_controls.py --output-dir outputs/observation` from the repository root.

`python replay_level1.py` (CPU, seconds; tested in the vjepa_probe environment; it imports the released readout modules, so DATA_ROOT defaults to code/observation_controls/project)
aggregates the required locally generated files under `predictions/observation_controls/` with the released metric code
(`genesis_tc.r2`, `m_cls.balanced_accuracy`) and compares with
- `paper_values_table19.csv` (648 printed Table 19 values),
- `paper_values_figure5_annotations.csv` (48 printed fixed-readout losses of Figure 5),
- `source_summary_values.csv` (full-precision values of the original run summaries).
Outputs: `replay_errors.csv` (summary), `replay_cells.csv` (per cell).

Historical result (2026-11-26): 966 cells with original per-sample predictions reproduce the run summaries exactly (max abs error 0);
Table 19: 648 / 648 exact at 3 decimals; Figure 5 annotations: 45 exact, 3 differ in the last printed digit (|error| <= 0.01).
The original intermediate features were deleted. A new Level 2 check requires locally regenerated features and reference predictions.
Level 3 (`replay_level3_material.py`): DINOv3-L features of 12 synthetic-material test videos (original-shape design, split seed 91801)
were re-extracted on CPU with the released per-frame extractor and passed through the released Fixed heads (normal, first frame,
last frame) and the first/last-frame Refit heads (MLP and ridge): predicted class identical in 120/120 cases; max score difference
0.073 (MLP logits) / 0.007 (ridge), consistent with CPU vs GPU numerical differences (the original reference predictions came from GPU-extracted features).
Command: `DATA_ROOT=<release>/code/observation_controls/project MASS_PROBE_ROOT=<root with cache/hf> python replay_level3_material.py --videos <genesis_material_pack>/01_data --n 12 --device cpu`
(add `--device cuda:0` on a GPU node; ~6 min on 2 CPU threads, 6 GB RAM).
