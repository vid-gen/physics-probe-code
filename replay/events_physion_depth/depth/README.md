# Replay: native depth
* `replay_depth_level1.py` (CPU, level 1): recomputes sequence means from the per-frame metrics and the 45 cells of
  Table 23 plus 15 numbers of the appendix text from the released per-sequence summaries; output `replay_depth_level1.csv`.
* `replay_depth_level3_compare.py` (GPU, level 3): compares a re-run of `vn_infer.py` + `vn_eval.py` for one sequence
  (Bonn crop crowd2, 110 frames, all 9 settings) with the released summaries.
