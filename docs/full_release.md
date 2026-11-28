# Full experimental release

For the bundled CPU examples, start with the [repository README](../README.md). Commands in this document run from the repository root. The sections below describe the complete experiment tree and the archived pipelines.

This is the research release accompanying the paper **"What Do Foundation Models Know About Physics?"**.
The paper probes frozen visual, video, generative, audio and tactile foundation models with simple readouts for physical
properties (mass, material), physical states and dynamical parameters in simulated Genesis scenes, physical events
(IntPhys2, SSv2 collisions, Physion++), future states, native depth, and tests how those readouts depend on observation
changes (temporal order, viewpoint, shape, material) and on targeted interventions in representation space.

The GitHub repository contains the released project code, environment exports, result map, and replay/provenance documentation.
Trained readouts, intervention editors, sample/split/pair manifests, predictions, and retained feature records are supplied in
separate artifact ZIPs. Install these downloads into the repository root before replaying results; see [ARTIFACTS.md](../ARTIFACTS.md).
Raw dataset media and third-party backbone checkpoints are excluded. Some original heads and material-MLP input scalers were
never saved, and some values are checked against saved per-layer metrics rather than per-sample predictions.

The artifacts preserve distinct `vjepa21_vitg` and `vjepa21_vitG` paths. Extract and run them on a **case-sensitive Linux
filesystem**; case-insensitive extraction can merge different models. A project license has not yet been supplied; see
[LICENSE_STATUS.md](../LICENSE_STATUS.md).

## Directory layout

| Path | Content |
|---|---|
| `PAPER_RESULTS_MAP.csv`, `PAPER_RESULTS_MAP.md` | map from every printed table cell, plotted value and quoted number to run directory, model configuration, data split, readout, readout file, prediction file and code; known discrepancies between the paper and the released results |
| `MODEL_SOURCES.csv`, `MODEL_SOURCES.md` | third-party backbones: official entry, recorded or reconstructed revision where known, licence notes, loading configuration, conda environment |
| `model_loading/` | loading configurations, loading checks (`load_check.py`), and their records |
| `env/` | exported conda environments (`environment.yml`, `requirements.txt`, `versions.json`) and an environment -> entry-point table (`env/README.md`) |
| `code/<area>/` | source code of feature extraction, readout training, evaluation and plotting; `code/<area>/RUN_COMMANDS.md` gives the complete commands and the conda environment of every step |
| `readouts/<area>/` | released readouts and selection logs; available scalers, PCA, class maps, thresholds, selected layers and hyper-parameters; Fixed and per-condition Refit readouts stored separately; missing components documented in `DELETED_MATERIALS_AND_REBUILD.md` |
| `editors/` | intervention editors: pooled LEACE erasers with their PCA16 coordinates, native V-JEPA 2.1-L object / background token maps, configurations |
| `manifests/<area>/` | actual samples, splits and pairs used |
| `predictions/<area>/` | per-sample predictions (sample id, ground truth, prediction or continuous score, split, condition) |
| `replay/<area>/`, `replay/REPLAY_ERRORS.md` | small-sample replay scripts and error records (summary in `replay/REPLAY_ERRORS.md`) |
| `supplement_full_paco_20261112/` | full-PACO supplementary run (VideoMAEv2 ViT-g, VideoPrism Large, LTX-2.5, MiniMax-H3), with its own code, manifests, released readouts, predictions, acceptance records and README; shares the external data/model requirements |
| `DELETED_MATERIALS_AND_REBUILD.md` | materials that were deleted or never saved (features, some readout components) and how to rebuild them |
| `RELEASE_MANIFEST.csv`, `ARCHIVES.csv` | file paths, archive assignments, and installation catalog |
| `ARTIFACTS.md`, `LICENSE_STATUS.md` | artifact installation, provenance caveats, and unresolved project license status |

Areas (`<area>`):

| Area | Paper items | Commands |
|---|---|---|
| `visual_properties_layers_scale` | Tables 2, 10, 20; Figures 2, 3, 4, 11 | [`code/visual_properties_layers_scale/RUN_COMMANDS.md`](../code/visual_properties_layers_scale/RUN_COMMANDS.md) |
| `genesis_states_dynamics` | Tables 3, 8, 14, 15 | [`code/genesis_states_dynamics/RUN_COMMANDS.md`](../code/genesis_states_dynamics/RUN_COMMANDS.md) |
| `audio_tactile` | Tables 4, 7, 11, 12, 13, 17 | [`code/audio_tactile/RUN_COMMANDS.md`](../code/audio_tactile/RUN_COMMANDS.md) |
| `events_physion_depth` | Tables 5, 9, 16, 18, 23; Figures 7-10 | [`code/events_physion_depth/RUN_COMMANDS.md`](../code/events_physion_depth/RUN_COMMANDS.md) |
| `observation_controls` | Figure 5, Table 19 | [`code/observation_controls/RUN_COMMANDS.md`](../code/observation_controls/RUN_COMMANDS.md) |
| `interventions_editors` | Figure 6, Tables 21, 22 | [`code/interventions_editors/RUN_COMMANDS.md`](../code/interventions_editors/RUN_COMMANDS.md), [`code/interventions_editors/native/RUN_COMMANDS_native.md`](../code/interventions_editors/native/RUN_COMMANDS_native.md) |
| full-PACO supplement | Table 2 (PACO material of four models, LTX-2.5 mass), Table 20 (LTX-2.5), Figures 2 and 3 (LTX-2.5 mass) | [`supplement_full_paco_20261112/code/RUN_COMMANDS.md`](../supplement_full_paco_20261112/code/RUN_COMMANDS.md) |
| model provenance | Table 6 | `MODEL_SOURCES.md` |

## Where to find each deliverable

| # | Deliverable | Location |
|---|---|---|
| 1 | Paper results map (run directory, model configuration, data split, readout, prediction file for every table / figure with data) | `PAPER_RESULTS_MAP.csv`, `PAPER_RESULTS_MAP.md` |
| 2 | Released project source and environment exports (feature extraction, training, evaluation, plotting; dependency versions and commands; external model code obtained separately) | `code/<area>/`, `code/<area>/RUN_COMMANDS.md`, `env/`. Specific files: `code/interventions_editors/edit_math.py`, `code/events_physion_depth/ssv2/readout/readout_ssv2.py`, `code/events_physion_depth/intphys/run_readout_v3.py` |
| 3 | Released readouts and documented missing components (available preprocessing, heads, class maps, thresholds, selection and hyper-parameters; Fixed and Refit separately) | `readouts/<area>/`, `supplement_full_paco_20261112/readouts/`; missing components are listed in `DELETED_MATERIALS_AND_REBUILD.md` section 2 |
| 4 | Intervention editors (LEACE, native V-JEPA object / background maps, fixed context / future readouts, donor pairs, oracle and control configurations) | `editors/`, `readouts/interventions_editors/`, `manifests/interventions_editors/` |
| 5 | Sample, split and pair manifests (RealImpact manifest and splits: `manifests/audio_tactile/realimpact/manifest_realimpact_full.csv`, `splits_material.json`, `splits_distance.json`; RCT tactile sample index, material partitions and validation / test pair ids: `manifests/audio_tactile/rct/`) | `manifests/<area>/`, `supplement_full_paco_20261112/manifests/` |
| 6 | Per-sample predictions (sample id, ground truth, prediction / score, split, condition) | `predictions/<area>/`, `supplement_full_paco_20261112/predictions/` |
| 7 | Separate full-PACO supplementary package (VideoMAEv2, VideoPrism, LTX-2.5, MiniMax-H3: code, manifests, weights incl. MLP weights stored in `weights/` sub-folders of the readouts, predictions, acceptance records) | `supplement_full_paco_20261112/` |
| 8 | Model sources, loading checks, replay scripts and error records, and rebuild instructions | `MODEL_SOURCES.*`, `model_loading/`, `replay/REPLAY_ERRORS.md`, `DELETED_MATERIALS_AND_REBUILD.md` |

## Environment and installation

- Linux x86_64 with NVIDIA GPUs (the results were produced on H100 80 GB). Feature extraction needs one GPU per process; the
  largest backbones (LTX-2.5 22B, MiniMax-H3, DINOv3 7B, Qwen3-VL-8B) need 36-70 GB of GPU memory.
  Level-1 replays run on CPU; consult each area's commands for training and evaluation requirements.
- Each step runs in one of the conda environments under `env/` (`env/README.md` lists which environment runs which entry point;
  `RUN_COMMANDS.md` repeats it per command). Create the environment from its `environment.yml`, or install its
  `requirements.txt` into the listed Python version. The CUDA-tagged PyTorch pins require the matching PyTorch wheel index:
  for `vjepa_probe`, use `PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu124` for the pip phase, as in the quick start below.
  Other environments can use different CUDA builds; check `env/README.md` and the environment's pins.
  Packages installed from official source repositories are listed with their repository and commit where recorded.
  Recreating these exported environments on a new machine has not been validated as part of packaging.
- The environments were exported from the machine that produced the results at release time; key package versions match
  the ones used for the runs, but they are not frozen snapshots taken at run time.
- Genesis simulator: the version used when the Genesis datasets were generated was not recorded. The exported simulation
  environment (`env/genesis_sim2/`) contains `genesis-world==1.3.3` (inferred from the exported environment). Re-rendering can vary across simulator or driver versions.
- Third-party model repositories and checkpoint files are separate dependencies. Where an extractor or loader imports an
  official repository (for example V-JEPA 2, VideoMAEv2, VGGT, Video Depth Anything), obtain the version documented in
  `MODEL_SOURCES.csv` and follow the area's `RUN_COMMANDS.md` and `model_loading/README.md` setup. Some extraction wrappers
  expect a local third-party module path in addition to an environment variable; the full-PACO VideoMAEv2 replay records its
  missing `modeling_finetune.py` dependency in `replay/REPLAY_ERRORS.md`.
- CPU replay from the assembled artifacts does not require raw media or backbone downloads. Feature extraction, applying heads
  to new inputs, and rebuilding missing heads/scalers do require the corresponding data, model weights, and external code.

## Environment variables

The pipelines use the following root variables (Python reads them with `os.environ.get`, shell scripts with `${VAR}`).
Set them for feature extraction, training, and data regeneration; Level-1 replay uses the assembled release files:

| Variable | Points to |
|---|---|
| `DATA_ROOT` | datasets and generated data (ABO / PACO images and masks, Genesis data packages, RealImpact, RCT, IntPhys2 and SSv2 frame caches, Physion++, Bonn / TUM). The expected sub-folders are listed at the top of each `RUN_COMMANDS.md` |
| `MODEL_ROOT` | model weights / Hugging Face cache (`hub/models--<org>--<name>`), other checkpoints as listed in `MODEL_SOURCES.csv` |
| `OUTPUT_ROOT` | features, run outputs, logs and results written by the pipelines |
| `CODE_ROOT` | the code directory of an area when scripts are run from elsewhere (used by the Genesis pipeline: `code/genesis_states_dynamics`) |

Additional variables used by individual areas (all have defaults relative to the release or to the four roots above):

| Variable | Area | Points to / meaning |
|---|---|---|
| `VPLS_CODE`, `PROBE_REPO`, `CANON_ROOT`, `GENESIS_CODE` | visual properties (set by `source code/visual_properties_layers_scale/env.sh`) | area code directory; shared research-code tree (`code/visual_properties_layers_scale/probe_repo`); canonical manifests (`manifests/visual_properties_layers_scale/canon`); Genesis code (`code/genesis_states_dynamics`) |
| `MASS_PROBE_ROOT` | visual properties, Genesis, events | root of the original project layout used by the shared `mass_probe` library (defaults to `DATA_ROOT`); model checkpoints are resolved under `$MASS_PROBE_ROOT/cache/hf` |
| `PROJECT_ROOT`, `SSV2_PROJECT_ROOT` | events | root of the original project layout for the IntPhys / SSv2 extraction wrappers (contains `data/manifests`, frame caches) |
| `INTPHYS_MANIFEST_DIR`, `EI_FEAT_ROOT`, `VN_OUT` | events | IntPhys manifests (default `manifests/events_physion_depth/intphys`); IntPhys feature directory (default `$OUTPUT_ROOT/features/intphys2`); native-depth outputs (default `$OUTPUT_ROOT/vda_native_out`) |
| `VGGT_SRC`, `VDA_REPO`, `VJEPA2_REPO`, `VIDEOMAEV2_REPO` | events, visual properties | checkouts of the official VGGT (commit a288dd0), Video Depth Anything, V-JEPA 2 and VideoMAEv2 repositories |
| `GENESIS_FEATURE_ROOT`, `B_GENESIS_DATASET` | Genesis | Genesis feature directory; dataset selector (`main` by default) |
| `GENESIS_MAIN_ROOT`, `GENESIS_DECORRELATED_ROOT`, `GENESIS_MANIFEST`, `GENESIS_LABELS_CSV`, `GENESIS_DATASET` | interventions | Genesis main package (default `$DATA_ROOT/genesis_main`); decorrelated supplement (default `$DATA_ROOT/genesis_decorrelated`); locked manifest; label file; `main` or `decorrelated` |
| `PROBE_MATH_DIR`, `NIGHT_FEATURE_LOADER_DIR` | interventions | helper-module directories inside `code/interventions_editors/` (defaults set by the scripts) |
| `SUPP_ROOT`, `SUPP_CODE` | full-PACO supplement | the supplement folder and its `code/` directory (`source supplement_full_paco_20261112/code/env.sh`) |
| `HF_HOME`, `HF_HUB_OFFLINE`, `XDG_CACHE_HOME` | several | Hugging Face cache (defaults to `MODEL_ROOT`), offline mode, cache directory of the rendering tools |
| `V2F_SAVE_HEADS`, `BUILD_FINAL_OUT`, `REPLAY_OUT` | several | optional output locations (save readout heads; audio table builder output; replay output) |
| `CONDA_SH` | job scripts | path of conda's `etc/profile.d/conda.sh` used to activate the environments (default `$HOME/miniforge3/etc/profile.d/conda.sh`) |
| `RUN_NODE` | several job scripts | optional: restrict an archived job script to one host name; unset means no restriction |

Other upper-case variables read by the scripts (thread counts, memory caps, queue settings, window / view selectors such as
`P_WIN`, `V_WIN`, `V_VIEW`, `M_SET`) are run-time options with defaults; the commands that set them are in `RUN_COMMANDS.md`.

Some output column names, log messages and the folder names of the original data packages are in Chinese, following the
original implementation; they are kept unchanged so that the code runs against the original data layout.

## Quick start: install artifacts and replay a paper number

Use a case-sensitive Linux filesystem. The code checkout alone does not contain the readouts and predictions needed for replay.
Place the supplied artifact ZIPs in one download directory, then install them from the repository root:

```bash
cd /path/to/repository
python tools/install_artifacts.py --archive-dir /path/to/downloads --root .

PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu124 \
  conda env create -n vjepa_probe -f env/vjepa_probe/environment.yml
conda activate vjepa_probe
```

The environment pins `torch==2.6.0+cu124` and `torchvision==0.21.0+cu124`; the PyTorch index above supplies those wheels.
The following Level-1 example recomputes Figure 5 and Table 19 from the released predictions on CPU. It needs no backbone
checkpoint or dataset media. Other replays may use saved per-layer metrics where per-sample predictions were not retained.

Replay scripts rewrite result/error records in place. Preserve the original download and run in a disposable copy of the
**assembled** release (about 41 GB if the filesystem cannot share copied file data):

```bash
replay_copy=$(mktemp -d "${TMPDIR:-/tmp}/physics-replay.XXXXXX")
cp -a --reflink=auto . "$replay_copy/release"
cd "$replay_copy/release/replay/observation_controls"
OMP_NUM_THREADS=4 python replay_level1.py
```

Each `replay/<area>/README.md` lists its scripts, environment, outputs, and comparison with the paper.
`replay/REPLAY_ERRORS.md` summarises the archived CPU/GPU replay results and pending checks.

## Data

Dataset media (images, videos, audio, tactile recordings, depth maps) are not redistributed. The release contains the
manifests, splits, pairings, labels and the generation code and parameters of the synthetic datasets. Obtain the public
datasets from their official sources (ABO, PACO, RealImpact, RCT, IntPhys2 / IntPhys 2019, Something-Something v2, Physion++,
Bonn RGB-D Dynamic, TUM RGB-D) under their licences, and regenerate the Genesis videos with the released generation code
(`code/genesis_states_dynamics/data_generation/`, supplementary packages under `code/observation_controls/` and
`code/interventions_editors/decorrelated_supplement/`). Place the data under `DATA_ROOT` as described in each
`RUN_COMMANDS.md`.

## Models and licences

Third-party backbone checkpoints are not included; trained readout/editor weights are part of the artifact downloads.
`MODEL_SOURCES.csv` / `MODEL_SOURCES.md` record source entries, revisions, loading configurations, and model-specific
licence notes. Some revisions were reconstructed after the runs; the BEATs and AnyTouch checkpoint revisions remain
unknown. Consult these records when obtaining the external dependencies.

Use of each third-party model is subject to its own terms. Project license status is recorded separately in
[LICENSE_STATUS.md](../LICENSE_STATUS.md).

## Known limitations

- Most intermediate features were deleted. Exceptions include the released IntPhys2 pooled features, LEACE PCA16 coordinates,
  and native V-JEPA pooled feature records. New-input use requires extracting the relevant features.
- Missing original readouts include candidate-layer single-image ridge/LDA heads for SigLIP 2, MAE, FLUX and DINOv3 S/B/H+/7B;
  the MiniMax-H3 mass ridge head; nonselected PACO LDA block heads; and all material-MLP input scalers. Some directories therefore
  contain selection logs only. Later final-block DINOv3 mass heads are supplied, and mass MLP heads include their scalers.
  Rebuild instructions and expected agreement are in `DELETED_MATERIALS_AND_REBUILD.md`.
- Some layerwise per-sample predictions were never saved; their metrics are supplied instead. Audio class probabilities were
  stored in float16, so near-tied argmax replay can differ from the full-precision run summaries.
- Some GPU replays (re-extracting features for a few samples) are still pending; their commands are in
  `replay/REPLAY_ERRORS.md`.
- The original plotting scripts of several figures were not found; reconstructed plotting scripts that redraw the figures
  from the released plotting data are provided and marked as such.
- Known differences between the paper and the released results (an LTX-2.5 material point and curves that use an earlier
  instance set, a different layer-selection rule for the LTX-2.5 row of Table 2, a retained ratio computed from rounded scores,
  three last-digit differences in Figure 5, rounded wording in the text, and the description of the WoW-1 conditioning
  latent) are listed in `PAPER_RESULTS_MAP.md`.
- The original-run deletion notes report dropout-related variation for some MLP retraining. The full-PACO acceptance records
  separately report deterministic same-feature reruns and identify an older dropout note as stale. Consult the relevant run's
  evidence; re-extracted feature differences can also change predictions.
- Software environments were exported at release time from the machine that produced the results, not frozen at run time.
