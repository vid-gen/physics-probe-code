# manifests/events_physion_depth

- `intphys/intphys_manifest_v1.csv` - all 1,432 IntPhys clips (IntPhys2 Main 1,012, IntPhys 2019 dev 360, IntPhys2 Debug 60) with
  law, quadruplet id, label (0 possible / 1 impossible), group key, difficulty; `src_path` is given relative to `<DATA_ROOT>`.
  `INTERFACE_READY` holds the MD5 of this released manifest (the readout checks it; the original manifest differed only in the absolute
  `src_path` prefix, original MD5 8166bcde598cc03efb247a0514123fd3).
  `intphys_splits_v1.json` - outer folds (`intphys2/sgkf5_seed{0,1,2}` used in the paper; also law-held-out and dev splits).
  `quadruplets.csv` - the possible/impossible pairing (2 + 2 clips per quadruplet).
  `intphys2_main_1012_clips.txt` - the clip list used for the PCA figures.
- `ssv2/` - SSv2 collision subset: `splits.csv` (video id, train/dev/test, original split, class id, weak label, template, objects),
  `manifest.csv` (decode audit of each video), `excluded_ids.csv` (previously inspected videos removed from test), `splits_meta.json`
  (rules and counts). Videos themselves are not redistributed.
- `physion/`, `depth/` - see the README in each folder.
