# Physion++ per-clip predictions

`<ckpt>/preds.parquet` (same encoders as `readouts/events_physion_depth/physion/`). Columns:
`uid` clip ID (= `manifests/events_physion_depth/physion/trials.parquet:uid`), `task` (logmass = log10 target mass,
speed = observed mean target speed in simulator units, plus contact/secondary targets), `head` (ridge for mass/speed),
`pool` (global/mask/concat/best; best = CV-selected, used in the paper), `layer` (0-based), `hparam` (ridge alpha),
`y` ground truth, `pred` prediction, `split` (readout/test), `set` (fit/val = CV fold role for readout clips, test),
`official` (True for the 768 official test clips; 128 of them are mass clips), `scenario`, `property`.
Readout-set rows are out-of-fold CV predictions of the selected configuration; test rows come from the refit on all
readout clips. Paper numbers: `head == 'ridge' & pool == 'best' & split == 'test' & official`.
