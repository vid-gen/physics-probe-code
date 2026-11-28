# replay/audio_tactile

`replay_level1.py` (CPU, about one minute) recomputes every number of Tables 4, 11, 12, 13, 17 and of the
"Material from Touch and Sound" paragraph from the released predictions, using the released metric code, and writes
`replay_cells.csv` (one row per cell) and `replay_errors.csv` (summary). Status values: exact, rounding (within the
3-decimal rounding of the paper), derived (bar lengths, recomputed from rounded values), float16_argmax (per-clip probabilities
were stored as float16; a few near-tied argmax decisions flip, max deviation 0.0011; the same cells computed from the
full-precision per-run logs match the paper within rounding).
Level 2 (re-predicting from saved features) is not possible because all intermediate features were deleted after the runs.
`replay_level3_cpu.py` re-extracts features for 16 samples with the released code and applies the released readouts, on CPU
(parts `audio` in env `audio_enc`; `tactile`, `tactile_sparsh` in env `touch_probe`; needs DATA_ROOT / MODEL_ROOT / OUTPUT_ROOT as in
code/audio_tactile/RUN_COMMANDS.md). Results (level-3 rows of replay_errors.csv):
- distance, fold 0 / seed 0, BEATs layer 8 mean, log-mel, RMS: probabilities within 0.0038 / 0.0002 / 0.0001 of the released
  float16 probabilities, argmax identical for all 16 clips;
- four-class material, fold 0, BEATs layer 4 onset: within 0.0016, argmax identical;
- tactile pixel baseline (PCA + projection) and SPARSH-MAE ViT-B (projection), partition 0 fold 0, 48 test pairs among 16 presses:
  pair scores within 4e-7 and 2e-6 of the released scores.
Level 1 uses `touch_probe` (numpy, pandas, pyarrow, torch). Set PYTHONDONTWRITEBYTECODE=1 to keep the tree clean.
