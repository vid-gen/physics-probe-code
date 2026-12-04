# Native Video Depth Anything-B evaluation (Table 22 and appendix "Context and Calibration")

The official Video-Depth-Anything-Base model (checkpoint `video_depth_anything_vitb.pth`, HF revision 7231d0c,
official repository commit 4f5ae23) is run on Bonn RGB-D dynamic (5 sequences; crop = frames 30-139,
and all frames) and TUM RGB-D fr3 dynamic (4 sequences, all frames) under nine input modes, then evaluated with
sequence-level affine alignment in disparity space.

| File | Role |
|---|---|
| `vda_gs.py` | model loading (strict, frozen) and `native_depth()` inference modes on top of the official repo (`VDA_REPO`) |
| `vn_data.py` | sequences, RGB-depth timestamp association (<=20 ms), GT validity (0.001-10 m), poses and intrinsics |
| `vn_infer.py` | inference for offline / stream / current / reverse / shuffle_s0-2 / stream_from24 / stream_from32 |
| `vn_metrics.py`, `ext_geom.py` | alignment (disparity main / depth secondary), coefficients (whole sequence, first 1/8/32 frames, per frame), AbsRel, delta1, TAE, static jitter |
| `vn_eval.py` | per sequence: assoc.csv, frame_metrics.csv, coefs.json, seq_summary.csv, coverage, audit |
| `vn_aggregate_core.py` | concatenated summary.csv and dataset means (mean of per-sequence means) |
| `test_vn.py`, `fake_raw.py`, `metrics_src.py` | CPU unit tests against reference implementations (`python test_vn.py` -> PASS) |

Table 22 rows: offline = `offline`, streaming = `stream`, single frame = `current`, reversed = `reverse`, shuffled = mean
of `shuffle_s0..2`; columns AbsRel / delta1 / TAE (masked) from rows `subset=all, domain=disp, coef=oracle_window`.
Appendix text: streaming with 32/8/0 context frames = `stream` / `stream_from24` / `stream_from32` and offline on
`subset=from32`; alignment fitted on the first 1/8/32 scored frames = `coef=prefix_1/8/32` of `offline`, `subset=all`.

Release changes: paths parameterised (`DATA_ROOT` -> `$DATA_ROOT/depth/{bonn,tum}/extracted`, `MODEL_ROOT` -> checkpoint,
`OUTPUT_ROOT`/`VN_OUT` -> outputs, `VDA_REPO`, `VDA_RUNTIME_PKGS` = a `pip install --target` directory with einops==0.4.1
and easydict); docstrings translated to English; the host name is no longer written to the inference metadata. The
original aggregation script also rendered an internal Markdown report; only its loading/averaging functions are
released (`vn_aggregate_core.py`). The DepthCrafter reference metric file used by one optional cross-check is a
third-party file and is not shipped. Numerics are unchanged.
Run commands: `RUN_COMMANDS_depth.md`.
