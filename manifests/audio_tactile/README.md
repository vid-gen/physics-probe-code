# manifests/audio_tactile

Sample lists, splits and pairs actually used. No audio or image files are included.

## realimpact/ (RealImpact, first hit of every recording position)
- `manifest_realimpact_full.csv` - the 20,400-row clip manifest used by every audio run (34 objects x 4 distances x 10 angles x
  15 microphones). Row order = feature row order (`manifest_row` = 0-based line index). Columns: clip_id, name (object),
  material_v2, in_material_exp (1 = one of the 28 material objects), hit0_row, angle, distance_mm (0/333/666/1000 = the four
  distance bins of approx. 0.23/0.56/0.90/1.23 m), mic (0-14; 7 = central microphone), peak_raw, rms_raw_db.
- `material_labels_realimpact_v2.csv` - object material labels.
- `clips_meta.json` - the global gain `g_all` applied to all clips of the raw-amplitude input (needed to rebuild the clips).
- `splits_distance.json` - object-held-out splits of the distance task: 5 test folds x 3 seeds (seeds re-draw validation objects).
- `splits_material.json` - material splits: `lomo` = material held-out, 4 folds (Ceramic, Metal, Plastic, Glass; initialisations
  0/1/2 share these splits); `looobj` = object held-out, 5 material-stratified folds (also the four-class classification folds).
- `object_split_membership.csv` - the same splits as a long table (task, split, seed, fold, held_material, object, role).
- `subset_distance_central_mic.csv` - the 1,360 central-microphone clips of Table 17 (34 objects x 40).
- `subset_material_28objects.csv` - the 16,800 clips of the 28 material objects (Tables 12, 13).
- `material_heldout_test_pairs.npz` - the 1,600,000 test pairs of Table 12 (i, j = manifest rows, same, fold), shared by all
  encoders, heads and seeds. `material_heldout_val_pairs.npz` - the 400,000 validation pairs (same format). Training pairs are
  drawn by `ri_material_probe.py` with fixed random seeds (not stored).
These are the only versions of the manifest and split files that were used: all distance runs share one `splits.json`
(md5 c959e74a...; the later Whisper run differs only in the stored manifest path) and all material runs share one
(md5 a2ccb2ff...).

## rct/ (RCT tactile dataset)
- `frame_index.parquet` / `frame_index.csv` - 29,104 usable frames (row order = feature row order, `feat_row`); paths relative
  to `DATA_ROOT`; `uniform5` marks the 5 frames averaged per press; `sequence_id` = press id.
- `frame_manifest_all.parquet` - all 29,279 frames incl. excluded ones (`exclude_reason`).
- `vjepa_clip_index.parquet` - 4-frame clip composition used by SPARSH-VJEPA.
- `press_index.csv` - 1,819 presses from 122 materials.
- `material_partitions/partition{0,1,2}_mat5fold_seed{0,1,2}.csv` - material partitions (fold, role train/val/test);
  partition 0 is the one reported in Tables 4 and 11.
- `pairs/test_pairs_press_partition{p}.csv`, `pairs/val_pairs_press_partition{p}.csv` - press-level test and validation pair IDs
  (a_id, b_id, label, same_sensor, same_category7, fold). Partition 0 test pairs: 13,770 positive, 68,850 negative.
