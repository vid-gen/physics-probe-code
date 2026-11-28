# Replay: observation controls (Figure 5, Table 19)

`python replay_level1.py` (CPU, seconds; tested in the vjepa_probe environment; it imports the released readout modules, so DATA_ROOT defaults to code/observation_controls/project)
recomputes every cell from `predictions/observation_controls/` with the released metric code
(`genesis_tc.r2`, `m_cls.balanced_accuracy`) and compares with
- `paper_values_table19.csv` (648 printed Table 19 values),
- `paper_values_figure5_annotations.csv` (48 printed fixed-readout losses of Figure 5),
- `source_summary_values.csv` (full-precision values of the original run summaries).
Outputs: `replay_errors.csv` (summary), `replay_cells.csv` (per cell).

Result (2026-11-26): 966 cells with released per-sample predictions reproduce the run summaries exactly (max abs error 0);
Table 19: 648 / 648 exact at 3 decimals; Figure 5 annotations: 45 exact, 3 differ in the last printed digit (|error| <= 0.01).
Level 2 (released heads applied to saved features) is not possible because the intermediate features were deleted.
Level 3 (`replay_level3_material.py`): DINOv3-L features of 12 synthetic-material test videos (original-shape design, split seed 91801)
were re-extracted on CPU with the released per-frame extractor and passed through the released Fixed heads (normal, first frame,
last frame) and the first/last-frame Refit heads (MLP and ridge): predicted class identical in 120/120 cases; max score difference
0.073 (MLP logits) / 0.007 (ridge), consistent with CPU vs GPU numerical differences (the released predictions come from GPU-extracted features).
Command: `DATA_ROOT=<release>/code/observation_controls/project MASS_PROBE_ROOT=<root with cache/hf> python replay_level3_material.py --videos <genesis_material_pack>/01_data --n 12 --device cpu`
(add `--device cuda:0` on a GPU node; ~6 min on 2 CPU threads, 6 GB RAM).
