# Original experiment verification: error summary

This file preserves the historical verification records of the original experiments. The numerical comparisons below
were performed using the original run outputs. They do not certify that all replay inputs are included in the current public package.

For a new replay, first run the corresponding experiment and generate its predictions, features, or summaries.
Reference-based comparisons also require a local reference prediction set. `RELEASE_MANIFEST.csv` lists packaged files;
full generated prediction/result folders are not published as precomputed downloads. The CPU observation-control example
separately uses two bundled files in `examples/data/observation_controls/`.

Per-item historical records and replay instructions:

| Area | Record | Scripts and instructions |
|---|---|---|
| Visual object properties, readout type, layers, model size (Tables 2, 10, 20; Figures 2, 3, 4, 11) | `replay/visual_properties_layers_scale/replay_errors.csv` | `replay/visual_properties_layers_scale/README.md` |
| Full-PACO supplementary run (Table 2 PACO cells of four models, LTX-2.5 mass; Table 20 LTX-2.5) | `paco_material_abo_mass/replay/replay_errors.csv` | `paco_material_abo_mass/replay/README.md` |
| Genesis physical states and dynamical parameters (Tables 3, 8, 14, 15) | `replay/genesis_states_dynamics/replay_errors.csv` | `replay/genesis_states_dynamics/README.md` |
| Audio and touch (Tables 4, 7, 11, 12, 13, 17) | `replay/audio_tactile/replay_errors.csv` | `replay/audio_tactile/README.md` |
| Physical events, Physion++, future states, native depth (Tables 5, 9, 16, 18, 23; Figures 7-10) | `replay/events_physion_depth/replay_errors.csv` (the file `replay_errors_physion_depth.csv` is a subset of it) | `replay/events_physion_depth/README.md` |
| Observation changes, Fixed / Refit (Figure 5, Table 19) | `replay/observation_controls/replay_errors.csv` | `replay/observation_controls/README.md` |
| Interventions and editors (Figure 6, Tables 21, 22) | `replay/interventions_editors/replay_errors.csv` (includes the rows of `native/replay_errors_native.csv`) | `replay/interventions_editors/README.md` |

Replay scripts use their documented root/path settings and import the experiment code. Columns of the historical records:
`item, level, n_samples, max_abs_err, metric_paper, metric_replay, status, note`.

## Replay levels

- **Level 1 (CPU)**: recompute metrics from locally generated per-sample prediction files with the released evaluation code.
  `max_abs_err` is the largest absolute difference to the original run summary or, where stated, to the printed value
  (differences up to 0.0005 are display rounding of three-decimal numbers).
- **Level 2 (CPU)**: apply the released readouts / editors to stored features and compare with local reference predictions.
  This requires locally available features (or reduced coordinates) and reference predictions; most original intermediate features were deleted
  (see `DELETED_MATERIALS_AND_REBUILD.md`).
- **Level 3 (GPU or CPU)**: re-extract features for a small number of samples with the released extraction code,
  apply the released readout, and compare with local reference per-sample predictions.

## Historical Level 1 checks: metrics from original predictions

| Area | Items checked | Largest error | Result |
|---|---|---|---|
| Visual properties, layers, model size | 11 groups (Tables 2, 10, 20; Figures 2, 3, 4, 11; Retained / rank columns; Figure 2 correlations) over about 0.9 M per-sample predictions | 0 for metrics; 5.0e-4 for the Figure 2 correlations (computed from the plotted values rounded to 4 decimals) | pass |
| Full-PACO supplement | 174 metrics of four models | 2.2e-16 against the metrics recorded at run time | pass; 22 of 23 comparable paper values agree directly, the LTX-2.5 material Retained value is discussed in `PAPER_RESULTS_MAP.md` |
| Genesis states and dynamics | Tables 3 (with ranks), 8, 14, 15; constant direction baseline | 0 | pass |
| Audio and touch | Tables 4, 11, 12, 13, 17 and Section 4 numbers (about 150 printed cells) | 0.0011 | pass; three cells of Tables 13 and 17 differ by at most 0.0015 because per-clip class probabilities were stored as float16 (near-tied argmax); full-precision per-run metrics in the selection logs agree to within rounding |
| Events, Physion++, future states, depth | 83 items (Tables 5, 9, 16, 18, 23; appendix numbers) | 5.4e-5 (depth metrics, display rounding) | exact |
| Observation changes | 966 cells with original per-sample predictions; Table 19 (648 printed cells); Figure 5 (48 annotated values) | 0 for the recomputation; 0.01 against three Figure 5 annotations | Table 19 exact; Figure 5: 45 exact, 3 differ in the last printed digit |
| Interventions and editors | Table 21 (810 cells), Figure 6(a)(b) plotted values, Table 22 (100 cells), Figure 6(c), appendix numbers | 0 against the original seed-mean tables; at most 0.0005 against printed values; 0.003 for values read from the Figure 6(a)(b) plot | match |

## Historical Level 2 checks: readouts / editors on stored features

| Area | Item | Samples | Largest error | Result |
|---|---|---|---|---|
| Events (Figures 7-10) | PCA refit from the original pooled features of the figure layer, 6 models | 1,012 clips | 4e-6 (explained variance in %, coordinates up to sign) | exact |
| Interventions (Table 21, Figure 6(a)(b)) | all per-seed experiments re-run from the released editors (stored PCA16 coordinates) | 72 result folders | 0 | bitwise identical |
| Interventions (Table 21) | per-sample exchange predictions recomputed from the editors | 288 | 0 | identical |
| Interventions, native V-JEPA 2.1-L (Table 22, Figure 6(c)) | fixed future and context heads on the original pooled baseline features | 2,232 | 4.4e-15 | match |
| Interventions, native V-JEPA 2.1-L | fixed future heads on the saved pooled predicted tokens after every deletion / exchange strength | 27,360 | 0 | match |
| Visual properties; observation changes; Physion++; native depth | - | - | - | not possible: features were deleted (see `DELETED_MATERIALS_AND_REBUILD.md`) |

## Historical Level 3 checks: fresh feature extraction

| Area | Item | Samples | Largest error | Result |
|---|---|---|---|---|
| Visual properties (Tables 2, 20; Figure 3) | DINOv3 ViT-L/16, block 24, ABO mass ridge; GPU re-extraction of the full ABO mass image set, released ridge head of the matching fold | 2,261 predictions (216 random-split test, 2,045 held-out-category) | 9.8e-15 (log2 kg) | **pass** (GPU). An earlier CPU smoke run on 16 images differed by up to 0.017 because the original features were extracted on GPU with bf16 autocast |
| Genesis states and dynamics (Tables 3, 14) | DINOv3 ViT-L/16 per-frame features for 8 Genesis episodes, released mass heads | 8 episodes, 24 head applications | 1.4e-16 | **pass** (GPU). Output: `replay/genesis_states_dynamics/replay_level3_dinov3_vitl16_frame_mass.csv` |
| Physion++ (Tables 9, 16) | V-JEPA 2 ViT-L features of 8 official mass test clips (GPU), released ridge heads for mass and speed | 8 clips x 2 targets | 3.3e-16 | **pass**. The released comparison script `replay/events_physion_depth/physion/replay_physion_level3.py` must read the heads with the flat key `H[f'{task}/ridge/best']` (the heads file stores flat keys such as `logmass/ridge/best`); the result above was obtained with that one-line change |
| Native depth (Table 23) | Video Depth Anything-B re-inference and re-evaluation of one Bonn sequence (crowd2), 9 settings (GPU) | 120 metric rows (AbsRel, delta1), 72 rows (TAE) | 0 | **pass** |
| Audio and touch | CPU re-extraction: BEATs, log-mel, RMS (Table 17), BEATs (Table 13), pixel baseline and SPARSH-MAE (Tables 4, 11) | 16 clips / 16 presses each | audio class probabilities within 0.0038 (references stored as float16); touch pair scores within 4.2e-7 (pixel baseline) and 1.9e-6 (SPARSH-MAE) on 48 test pairs | pass: argmax identical for all audio clips |
| Observation changes (Figure 5, Table 19 material) | DINOv3 ViT-L/16, 12 re-extracted test videos x (full, first frame, last frame) x (Fixed, Refit) on CPU | 120 predictions | 0.073 (class scores) | pass: predicted class identical 120/120; score differences are consistent with CPU vs GPU numerics |
| Full-PACO supplement | VideoMAEv2 ViT-g, 12 PACO images (8 with fallback instances), released linear head | - | - | **pending GPU**: the job stopped before extraction because the official VideoMAEv2 model definition is not shipped (third-party code). Place the official `models/modeling_finetune.py` of the VideoMAEv2 repository (revision in `MODEL_SOURCES.csv`) at `paco_material_abo_mass/code/shared/venc_code/venc/third_party/videomaev2/modeling_finetune.py`, then run `SUPP_ROOT=<supplement dir> DATA_ROOT=... MODEL_ROOT=... OUTPUT_ROOT=... sbatch replay/replay_level3_videomae.sh` from the supplement folder |
| Events: IntPhys2, SSv2 (Table 5, Table 18) | re-extract 8-16 clips and apply the released temporal readouts | - | - | **pending GPU**: per-time-step features need the IntPhys2 / SSv2 frame caches; commands in `code/events_physion_depth/RUN_COMMANDS.md` sections 1a and 2, then apply the heads in `readouts/events_physion_depth/` |
| Interventions, pooled (Table 21) | re-extract Genesis layer features and refit / apply fixed future heads | - | - | **pending GPU**: `code/interventions_editors/RUN_COMMANDS.md` steps 1-2 (feature extraction, then `run_readout.py --stage e0`) |
| Interventions, native V-JEPA 2.1-L (Table 22) | token-level LEACE edit + frozen native predictor | - | - | **pending GPU**: `code/interventions_editors/native/RUN_COMMANDS_native.md` (re-extract context tokens with `extract.py`, then `edit.py`); needs the official V-JEPA 2.1-L checkpoint and regenerated Genesis videos |
| Observation changes, regression targets | e.g. mass, mean speed on the Genesis main set | - | - | not run: needs the main-set videos of the Genesis base package; same script pattern as the material replay |

The area files may still list "pending GPU" for items that were completed later; the table above preserves the later original verification status.
