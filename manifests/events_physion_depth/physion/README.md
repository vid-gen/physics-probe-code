# Physion++ sample manifest

* `trials.parquet`: all 1,990 clips (800 readout, 1,190 test). Key columns: `uid`, `split` (readout/test), `set`
  (fit/val/test), `cv5` (5-fold CV index on the readout set, stratified by scene x contact label), `scenario`, `property`,
  `official` (True for the 768 official test clips = 384 copy0/copy1 pairs, `pair_key`), `mass_task` (mass_collision and
  mass_waterpush clips used for the mass target), `y_logmass`, `y_speed`, `y_logspeed`, `y_ocp`, `sfp` (start frame for
  prediction; frames used = rint(linspace(0, sfp-1, 32))), plus metadata from the official pkl/csv files and human
  responses (`human_pyes`, `human_acc`, `human_n`) for the official clips.
* `trials_core.csv`: the columns above needed for Tables 9 and 16, as CSV.
* `trials_index.json`: the trial list read by the feature extractor.
* `trials_summary.json`: consistency checks (768/768 official clips matched, labels and sfp agree with the official csv).
No video frames or masks are included; they are regenerated from the public data with `code/events_physion_depth/physion/scripts/`.
