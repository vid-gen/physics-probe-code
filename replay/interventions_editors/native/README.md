# Replay: native V-JEPA 2.1-L predictor interventions

Before replay, run the experiment workflow in `code/interventions_editors/RUN_COMMANDS.md` and provide its generated predictions, features, or summaries at the paths expected by the selected script. Full generated outputs are not bundled with this release. Reference-based comparison scripts also need a local reference prediction set. The numerical results reported below are historical checks of the original experiments; they are not a fresh validation of a downloaded package.

After generating the required run outputs, run from this script directory (CPU, numpy; uses `code/interventions_editors/native/core.py`):
```
python replay_native_level1.py   # Table 21 (100 cells), Figure 6(c) values, Appendix F oracle context readouts, from locally generated per-sample predictions
python replay_native_level2.py   # fixed heads applied to locally generated pooled features vs local reference predictions
```
Outputs: `replay_native_level1_values.csv` (paper value vs replay for every compared number), `replay_native_level2_checks.csv`,
summary in `replay_errors_native.csv`. Paper values are listed in `paper_values_table21.csv`.
Historical result: all 100 Table 21 cells and the 6 Appendix oracle numbers equal the replay after rounding to 3 decimals (max unrounded difference 5.0e-4,
i.e. rounding only; 0 difference to the original seed-mean table); Level 2 max |difference| 4.4e-15.
Level 3 (re-extracting tokens on GPU and re-running the edits) was not run; commands are in `code/interventions_editors/native/RUN_COMMANDS_native.md`.
