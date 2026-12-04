# Replay: Physion++

Before replay, run the experiment workflow in `code/events_physion_depth/RUN_COMMANDS.md` and provide its generated predictions, features, or summaries at the paths expected by the selected script. Full generated outputs are not bundled with this release. Reference-based comparison scripts also need a local reference prediction set. The numerical results reported below are historical checks of the original experiments; they are not a fresh validation of a downloaded package.
* `replay_physion_level1.py` (CPU, level 1): recomputes Tables 9 and 16 from locally generated predictions with the released
  evaluation code and controls; output `replay_physion_level1.csv`. Historical check: all 29 printed numbers reproduced; bootstrap CIs
  identical to the original run (difference 0).
* `replay_physion_level3.py` (GPU, level 3): applies the released heads to features re-extracted with the released
  extractor for 8 official mass test clips (V-JEPA 2 ViT-L) and compares with local reference predictions
  (`replay_physion_level3.csv` once run). The original features were deleted; a new Level 2 check requires regenerated features and reference predictions.
