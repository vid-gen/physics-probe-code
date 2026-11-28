# predictions/audio_tactile

Per-sample predictions of every configuration reported in Tables 4, 11, 12, 13 and 17.

## audio/
- `distance_central_mic_linear/<enc>_raw_mic7_<pool>_L<layer>_linear.csv` (Table 17): manifest_row, clip_id, object, distance_mm,
  y_true_bin, y_pred_bin, prob_bin0..3 (class probabilities, stored as float16 in the original run), fold, seed (0-2).
- `material_multiclass_object_heldout_linear/<enc>_raw_looobj_<pool>_L<layer>_linear.csv` (Table 13): out-of-fold predictions
  for the 16,800 clips: manifest_row, clip_id, object, y_true, y_pred, prob_<material>, fold, seed. `majority_...csv` is the
  majority-class baseline.
- `material_heldout_linear_projection/<enc>_raw_lomo_<pool>_L<layer>_H1.npz` (Table 12): scores[seed, pair] (cosine of the
  projected pair, float16), seed, i, j (manifest rows), same (1 = same material), fold, held_material, auroc[seed, fold]
  (computed from full-precision scores).
Layer numbers in file names are real layer indices (Whisper / Qwen: 8, 16, 24, 32). `pool`: mean = whole 2-s clip,
onset = first ~0.5 s, na = no pooling (log-mel statistics, RMS level).
Because probabilities were stored in float16, a few near-tied argmax decisions differ from the full-precision runs
(largest effect 0.0011 accuracy, see replay/audio_tactile/replay_errors.csv); the full-precision per-run metrics are in
`readouts/audio_tactile/audio/selection_logs/`.

## tactile/
`<configuration>/partition{0,1,2}/{cosine,contrastive_projection}/`:
- `pred_seq.parquet` - every test press pair: a_id, b_id, label (1 = same material), sim (score), threshold (chosen on
  validation materials), pred, fold, split_seed, level, same_sensor, same_category7.
- `sims_val_seq.parquet` - validation-pair scores used to pick the epoch / threshold.
- `rows_metrics.csv`, `rows_per_fold.csv`, `rows_threshold.csv` - metrics as computed by the evaluation engine (AUROC with
  1,000-sample material-cluster bootstrap CI, thresholds).
Configuration names: `<encoder>__<input>__<pool>__L<layer>`; input `inmain`/`video4`/`bgsub` = background-subtracted (D),
`official`/`inofficial` = raw (R). Tables 4 and 11 use partition 0.
