# Replay: native depth

Before replay, run the experiment workflow in `code/events_physion_depth/RUN_COMMANDS.md` and provide its generated predictions, features, or summaries at the paths expected by the selected script. Full generated outputs are not bundled with this release. Reference-based comparison scripts also need a local reference prediction set. The numerical results reported below are historical checks of the original experiments; they are not a fresh validation of a downloaded package.
* `replay_depth_level1.py` (CPU, level 1): recomputes sequence means from the per-frame metrics and the 45 cells of
  Table 22 plus 15 numbers of the appendix text from locally generated per-sequence summaries; output `replay_depth_level1.csv`.
* `replay_depth_level3_compare.py` (GPU, level 3): compares a re-run of `vn_infer.py` + `vn_eval.py` for one sequence
  (Bonn crop crowd2, 110 frames, all 9 settings) with a local reference set of summaries.
