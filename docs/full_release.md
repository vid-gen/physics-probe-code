# Full experimental release

For the bundled CPU examples, start with the [repository README](../README.md). Commands in this document run from the repository root. The sections below describe the complete experiment tree and the archived pipelines.

This is the research release accompanying the paper **"What Do Foundation Models Know About Physics?"**.
The paper probes frozen visual, video, generative, audio and tactile foundation models with simple readouts for physical
properties (mass, material), physical states and dynamical parameters in simulated Genesis scenes, physical events
(IntPhys2, SSv2 collisions, Physion++), future states, native depth, and tests how those readouts depend on observation
changes (temporal order, viewpoint, shape, material) and on targeted interventions in representation space.

The GitHub repository contains the released project code, environment exports, result map, and replay/provenance documentation.
The [artifact guide](../ARTIFACTS.md) lists Genesis videos and states, split manifests, trained readouts and fitted editors. The [ABO input guide](../ABO_DATA.md) covers upstream catalog images, local foreground segmentation and the experiment manifests. Choose the inputs for your experiment, then extract features with the official backbone and generate predictions. The two [bundled CPU examples](../README.md) include their own test inputs.

The artifacts preserve distinct `vjepa21_vitg` and `vjepa21_vitG` paths. Extract and run them on a **case-sensitive Linux
filesystem**; case-insensitive extraction can merge different models. Project license: [MIT](../LICENSE).

## Directory layout

| Path | Content |
|---|---|
| `PAPER_RESULTS_MAP.csv`, `PAPER_RESULTS_MAP.md` | map from every printed table cell, plotted value and quoted number to run directory, model configuration, data split, readout, readout file, prediction file and code; known discrepancies recorded by the original experiment-to-paper checks |
| `MODEL_SOURCES.csv`, `MODEL_SOURCES.md` | third-party backbones: official entry, recorded and reconstructed revision identifiers, licence notes, loading configuration, conda environment |
| `model_loading/` | loading configurations, loading checks (`load_check.py`), and their records |
| `env/` | exported conda environments (`environment.yml`, `requirements.txt`, `versions.json`) and an environment -> entry-point table (`env/README.md`) |
| `code/<area>/` | source code of feature extraction, readout training, evaluation and plotting; `code/<area>/RUN_COMMANDS.md` gives the complete commands and the conda environment of every step |
| `readouts/<area>/` | readout weights and configurations, including scalers, PCA, class maps, thresholds, layers and hyperparameters. Fixed and per-condition Refit readouts have separate directories. See the [rebuild guide](../DELETED_MATERIALS_AND_REBUILD.md) for refitting and preprocessing |
| `editors/` | intervention editors: pooled LEACE erasers with their PCA16 coordinates, native V-JEPA 2.1-L object / background token maps, configurations |
| `manifests/<area>/` | actual samples, splits and pairs used |
| `predictions/<area>/` | historical layout for generated per-sample predictions (sample id, ground truth, prediction or score, split, condition) |
| `replay/<area>/`, `replay/REPLAY_ERRORS.md` | small-sample replay scripts and error records (summary in `replay/REPLAY_ERRORS.md`) |
| `paco_material_abo_mass/` | full-PACO supplementary run (VideoMAEv2 ViT-g, VideoPrism Large, LTX-2.5, MiniMax-H3), with code, manifests, retained readouts and a README; shares the external data/model requirements |
| `DELETED_MATERIALS_AND_REBUILD.md` | instructions for re-extracting features and rebuilding readout components |
| `RELEASE_MANIFEST.csv`, `ARCHIVES.csv` | file paths, archive assignments, and installation catalog |
| `ARTIFACTS.md`, `LICENSE`, `THIRD_PARTY_NOTICES.md` | artifact installation, MIT license, and third-party attribution |

Areas (`<area>`):

| Area | Paper items | Commands |
|---|---|---|
| `visual_properties_layers_scale` | Tables 2, 10, 20; Figures 2, 3, 4, 11 | [`code/visual_properties_layers_scale/RUN_COMMANDS.md`](../code/visual_properties_layers_scale/RUN_COMMANDS.md) |
| `genesis_states_dynamics` | Tables 3, 8, 14, 15 | [`code/genesis_states_dynamics/RUN_COMMANDS.md`](../code/genesis_states_dynamics/RUN_COMMANDS.md) |
| `audio_tactile` | Tables 4, 7, 11, 12, 13, 17 | [`code/audio_tactile/RUN_COMMANDS.md`](../code/audio_tactile/RUN_COMMANDS.md) |
| `events_physion_depth` | Tables 5, 9, 16, 18, 23; Figures 7-10 | [`code/events_physion_depth/RUN_COMMANDS.md`](../code/events_physion_depth/RUN_COMMANDS.md) |
| `observation_controls` | Figure 5, Table 19 | [`code/observation_controls/RUN_COMMANDS.md`](../code/observation_controls/RUN_COMMANDS.md) |
| `interventions_editors` | Figure 6, Tables 21, 22 | [`code/interventions_editors/RUN_COMMANDS.md`](../code/interventions_editors/RUN_COMMANDS.md), [`code/interventions_editors/native/RUN_COMMANDS_native.md`](../code/interventions_editors/native/RUN_COMMANDS_native.md) |
| full-PACO supplement | Table 2 (PACO material of four models, LTX-2.5 mass), Table 20 (LTX-2.5), Figures 2 and 3 (LTX-2.5 mass) | [`paco_material_abo_mass/code/RUN_COMMANDS.md`](../paco_material_abo_mass/code/RUN_COMMANDS.md) |
| model provenance | Table 6 | `MODEL_SOURCES.md` |

## Environment and installation

- Linux x86_64 with NVIDIA GPUs (the results were produced on H100 80 GB). Feature extraction needs one GPU per process; the
  largest backbones (LTX-2.5 22B, MiniMax-H3, DINOv3 7B, Qwen3-VL-8B) need 36-70 GB of GPU memory.
  Level-1 replays run on CPU; consult each area's commands for training and evaluation requirements.
- Each step runs in one of the conda environments under `env/` (`env/README.md` lists which environment runs which entry point;
  `RUN_COMMANDS.md` repeats it per command). Create the environment from its `environment.yml`, or install its
  `requirements.txt` into the listed Python version. The CUDA-tagged PyTorch pins require the matching PyTorch wheel index:
  for `vjepa_probe`, use `PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu124` for the pip phase, when creating that environment.
  Other environments can use different CUDA builds; check `env/README.md` and the environment's pins.
  The environment files list source repositories and recorded commit identifiers for packages installed from source. We exported the environments from the experiment machine at release time.
- The exported Genesis simulation environment (`env/genesis_sim2/`) specifies `genesis-world==1.3.3`. Use the released videos for the evaluated trajectories. Simulator and driver versions can affect re-rendered frames.
- Third-party model repositories and checkpoint files are separate dependencies. Where an extractor or loader imports an
  official repository (for example V-JEPA 2, VideoMAEv2, VGGT, Video Depth Anything), obtain the version documented in
  `MODEL_SOURCES.csv` and follow the area's `RUN_COMMANDS.md` and `model_loading/README.md` setup. The full-PACO VideoMAEv2 replay imports the upstream `modeling_finetune.py`. Its [setup instructions](../replay/REPLAY_ERRORS.md) give the required module path.
- For a CPU-only installation, run the [bundled examples](../README.md). Historical replay scripts consume predictions, intermediate features or metrics in the layout of the original runs; use the corresponding experiment guide to regenerate these files.

## Environment variables

The pipelines use the following root variables (Python reads them with `os.environ.get`, shell scripts with `${VAR}`).
Set them for feature extraction, training, and data regeneration:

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
| `SUPP_ROOT`, `SUPP_CODE` | full-PACO supplement | the supplement folder and its `code/` directory (`source paco_material_abo_mass/code/env.sh`) |
| `HF_HOME`, `HF_HUB_OFFLINE`, `XDG_CACHE_HOME` | several | Hugging Face cache (defaults to `MODEL_ROOT`), offline mode, cache directory of the rendering tools |
| `V2F_SAVE_HEADS`, `BUILD_FINAL_OUT`, `REPLAY_OUT` | several | optional output locations (save readout heads; audio table builder output; replay output) |
| `CONDA_SH` | job scripts | path of conda's `etc/profile.d/conda.sh` used to activate the environments (default `$HOME/miniforge3/etc/profile.d/conda.sh`) |
| `RUN_NODE` | several job scripts | optional: restrict an archived job script to one host name; unset means no restriction |

Other upper-case variables read by the scripts (thread counts, memory caps, queue settings, window / view selectors such as
`P_WIN`, `V_WIN`, `V_VIEW`, `M_SET`) are run-time options with defaults; the commands that set them are in `RUN_COMMANDS.md`.

Some output column names, log messages and the folder names of the original data packages are in Chinese, following the
original implementation; they are kept unchanged so that the code runs against the original data layout.

## Data

The five Genesis archives provide the main videos and states, changed viewpoints, new shapes, material controls and decorrelated friction. Use the [artifact guide](../ARTIFACTS.md) to identify the inputs for the selected experiment. The sample index gives each clip's scenario, split and repository-relative path. Simulation scripts in `code/genesis_states_dynamics/data_generation/`, `code/observation_controls/` and `code/interventions_editors/decorrelated_supplement/` are available for optional regeneration.

Build the ABO inputs locally using [ABO_DATA.md](../ABO_DATA.md). Obtain the other benchmark inputs (PACO, RealImpact, RCT, IntPhys2 / IntPhys 2019, Something-Something v2, Physion++, Bonn RGB-D Dynamic and TUM RGB-D) from their official sources. The area guides above describe their expected data layouts.

## Models and licences

Download backbone checkpoints from the official sources in [the model catalog](../MODEL_SOURCES.md), and trained readouts and editors from the [artifact repository](../ARTIFACTS.md). The catalog gives loading configurations and licence information. Its revision notes distinguish identifiers recorded during the experiments from those reconstructed later. For BEATs and AnyTouch, use the source and weight filename listed in each entry.

Use each third-party model under its original license. See [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) for source attribution.

## Reproducing the reported results

- Full experiments regenerate intermediate features, per-example predictions and reports. The CPU examples carry their own small inference inputs or test predictions.
- The [rebuild guide](../DELETED_MATERIALS_AND_REBUILD.md) describes how to fit candidate-layer single-image ridge/LDA heads for SigLIP 2, MAE, FLUX and DINOv3 S/B/H+/7B, the MiniMax-H3 mass ridge head, and PACO LDA heads at additional blocks. It also gives the training-split preprocessing for material MLP heads. The release includes the later final-block DINOv3 mass heads and the fitted scalers for mass MLP heads.
- The [results map](../PAPER_RESULTS_MAP.md) identifies the score records for layerwise comparisons. Audio class probabilities were stored in float16. Rounding can change the predicted class when two full-precision scores are nearly tied.
- The [replay records](../replay/REPLAY_ERRORS.md) report comparisons on newly extracted features, including 2,261 DINOv3 ABO mass predictions. They also list the inputs and commands for individual GPU checks.
- Reconstructed plotting scripts are labelled in the release and redraw their figures from the specified inputs.
- Known differences between the paper and the released results (an LTX-2.5 material point and curves that use an earlier
  instance set, a different layer-selection rule for the LTX-2.5 row of Table 2, a retained ratio computed from rounded scores,
  three last-digit differences in Figure 5, rounded wording in the text, and the description of the WoW-1 conditioning
  latent) are listed in `PAPER_RESULTS_MAP.md`.
- The original-run deletion notes report dropout-related variation for some MLP retraining. The full-PACO acceptance records
  separately report deterministic same-feature reruns and identify an older dropout note as stale. Consult the relevant run's
  evidence; re-extracted feature differences can also change predictions.
