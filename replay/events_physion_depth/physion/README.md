# Replay: Physion++
* `replay_physion_level1.py` (CPU, level 1): recomputes Tables 9 and 16 from the released predictions with the released
  evaluation code and controls; output `replay_physion_level1.csv`. All 29 printed numbers reproduced; bootstrap CIs
  identical to the original run (difference 0).
* `replay_physion_level3.py` (GPU, level 3): applies the released heads to features re-extracted with the released
  extractor for 8 official mass test clips (V-JEPA 2 ViT-L) and compares with the released predictions
  (`replay_physion_level3.csv` once run). Level 2 is not possible: the original features were deleted.
