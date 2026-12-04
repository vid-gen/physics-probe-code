# replay/audio_tactile

Before replay, run the experiment workflow in `code/audio_tactile/RUN_COMMANDS.md` and provide its generated predictions, features, or summaries at the paths expected by the selected script. Full generated outputs are not bundled with this release. Reference-based comparison scripts also need a local reference prediction set. The numerical results reported below are historical checks of the original experiments; they are not a fresh validation of a downloaded package.

`replay_level1.py` (CPU, about one minute) aggregates the supported numbers of Tables 4, 11, 12, 13, 17 and of the
"Material from Touch and Sound" paragraph from locally generated predictions, using the released metric code, and writes
`replay_cells.csv` (one row per cell) and `replay_errors.csv` (summary). Status values: exact, rounding (within the
3-decimal rounding of the paper), derived (bar lengths, recomputed from rounded values), float16_argmax (per-clip probabilities
were stored as float16; a few near-tied argmax decisions flip, max deviation 0.0011; the same cells computed from the
full-precision per-run logs match the paper within rounding).
The original intermediate features were deleted after the runs. A new Level 2 check requires locally regenerated features and reference predictions.
`replay_level3_cpu.py` re-extracts features for 16 samples with the released code and applies the released readouts, on CPU
(parts `audio` in env `audio_enc`; `tactile`, `tactile_sparsh` in env `touch_probe`; needs DATA_ROOT / MODEL_ROOT / OUTPUT_ROOT as in
code/audio_tactile/RUN_COMMANDS.md). Historical results (level-3 rows of `replay_errors.csv`):
- distance, fold 0 / seed 0, BEATs layer 8 mean, log-mel, RMS: probabilities within 0.0038 / 0.0002 / 0.0001 of the original reference
  float16 probabilities, argmax identical for all 16 clips;
- four-class material, fold 0, BEATs layer 4 onset: within 0.0016, argmax identical;
- tactile pixel baseline (PCA + projection) and SPARSH-MAE ViT-B (projection), partition 0 fold 0, 48 test pairs among 16 presses:
  pair scores within 4e-7 and 2e-6 of the original reference scores.
Level 1 uses `touch_probe` (numpy, pandas, pyarrow, torch). Set PYTHONDONTWRITEBYTECODE=1 to keep the tree clean.
