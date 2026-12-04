# Physion++ target-mass and observed-speed readouts (Tables 9 and 15)

Frozen video encoders, ridge readouts on time-pooled features of the observed (truncated) Physion++ videos.

| File | Role |
|---|---|
| `scripts/download_physionpp.sh` | download the public Physion++ readout/test/human zips |
| `scripts/safe_pkl.py`, `scripts/rle.py` | restricted unpickler for the dataset pkl files; COCO-RLE decoder for the id masks |
| `scripts/extract_meta.py` | per-trial metadata/labels (velocities, positions, masses) from the pkl files |
| `scripts/prep_frames.py` | 32-frame cache `rint(linspace(0, sfp-1, 32))` resized 256->384 (INTER_AREA) and target masks |
| `scripts/build_trials.py` | trial table `meta/trials.parquet` (labels, targets, 5 CV folds, official-768 alignment, human P(yes)) |
| `extract_physionpp.py` | feature extraction through `../venc` (per layer: spatial mean and target-mask weighted mean per time slice) |
| `readout_lib.py`, `readout_physionpp.py` | readouts (GPU, fp64): 5-fold CV on the 800 readout clips selects pooling, layer and ridge alpha, refit on all readout clips, one evaluation on the test clips; bootstrap CIs (1000 resamples, seed 20261024) |
| `physion_controls.py` | label-only controls: scene mean, and simulator speed + scene (computation copied verbatim from the original table-building script) |
| `tests/` | CPU unit tests (`test_extract.py` with a fake encoder, `test_batched.py`, `test_readout.py`; the latter needs the SSv2 `numerics.py`, set `SSV2_READOUT_DIR`) |

Targets: `logmass` = log10 target mass on the mass_collision and mass_waterpush scenes (133 readout clips, 186 test
clips of which 128 official); `speed` = mean target speed over the observed window (800 readout clips, 1190 test clips of
which 768 official, ten scenes). Paper numbers use the official test clips (`official == True`).
The scene-demeaned R2 subtracts within-scene means from targets and predictions separately before pooling the ten scenes.

Notes on the release copy: paths are parameterised (`DATA_ROOT`, `OUTPUT_ROOT`, `MODEL_ROOT`); the protocol-version
label hashed into the feature metadata was renamed to `physionpp-v1` (it only drives the skip-if-complete check); the
internal summary/table-rendering scripts and queue task generators are not included. Numerics are unchanged.
Run commands: `RUN_COMMANDS_physion.md`.
