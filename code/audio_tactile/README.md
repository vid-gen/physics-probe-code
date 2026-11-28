# code/audio_tactile

Source code behind the audio (RealImpact) and tactile (RCT) results: Tables 4, 7, 11, 12, 13, 17 and the
"Material from Touch and Sound" paragraph. Full commands: `RUN_COMMANDS.md`.

- `audio/src/`, `audio/final/` - RealImpact pipeline: manifest (`ri_build_manifest.py`), 2-s clips (`ri_export_clips.py`), feature extraction
  (`ri_extract.py` for BEATs / random BEATs / log-mel, `ri_extract_audiomae.py`, `ri_extract_ast.py`, `ri_extract_whisper.py`,
  `ri_extract_qwenomni.py`), readouts and evaluation (`ri_distance_probe.py` Table 17, `ri_material_probe.py` Table 12,
  `ri_material_multiclass.py` Table 13), configuration selection and result tables (`../final/build_final.py`; its output
  labels are Chinese, kept unchanged), batched L-BFGS (`probe_multi/lbfgs_batched.py`), shared helpers (`common.py`).
- `tactile/` - RCT pipeline: `src/touch_probe/` (data, splits, pairs, encoder adapters, projection, metrics),
  `engine/` (feature extraction `extract.py`, per-unit evaluation `evaluate.py`, aggregation, config tables in `engine/tables/`),
  `scripts/` (original index / split / pair builders, encoder extraction entry points), `configs/`.

Only path parameterisation (`DATA_ROOT`, `MODEL_ROOT`, `OUTPUT_ROOT`) and translation / clean-up of docstrings and messages were
applied; the computation is unchanged. The scheduling wrapper that dispatched the tactile units to GPUs is not included
(it only ran `engine/extract.py` / `engine/evaluate.py` with the arguments listed in RUN_COMMANDS.md).
Third-party repositories (BEATs, Sparsh, TVL, UniTouch, AnyTouch, T3, V-JEPA) are not copied; see `MODEL_SOURCES.csv`.
No paper figure belongs to this area, so there is no plotting script.
