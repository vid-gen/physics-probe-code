# Native Video Depth Anything-B: per-sequence and per-frame results

`vda_native_out/<variant>/<seq>/` for variant in {bonn_lit (Bonn crop, frames 30-139), bonn_full, tum_full}:
* `frame_metrics.csv`: per scored frame `eval_idx` (frame index within the variant, see the manifest), `setting` (input
  mode), `subset` (all / from32 = frames 32 onward / first500), `domain` (disp = main disparity-space alignment, depth =
  secondary), `coef` (oracle_window = one alignment per sequence, prefix_1/8/32 = fitted on the first N scored frames,
  oracle_frame = per-frame), `abs_rel`, `delta1`, `n_valid` (valid GT pixels).
* `seq_summary.csv`: frame-averaged AbsRel/delta1, means outside the prefix (`*_post`), TAE masked/unmasked, static
  jitter, alignment scale/shift; one row per setting x subset x domain x coef.
* `coefs.json` alignment coefficients; `coverage.*` GT coverage; `audit.json` determinism and validity checks;
  `raw_meta/<setting>.json` inference metadata (covered frames, shuffle permutation, timing, model configuration).
* `summary.csv`: all `seq_summary.csv` rows concatenated. Table 23 = mean over sequences of `subset=all, domain=disp,
  coef=oracle_window`; shuffled = mean of shuffle_s0..2.
The raw float16 disparity maps (about 39 GB) are not included; they are regenerated with `vn_infer.py`.
