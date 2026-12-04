<div align="center">

# What Do Foundation Models Know About Physics?

**Reading physical information from frozen models and testing how they use it for prediction.**

English | [简体中文](docs/i18n/README_zh.md)

<p>
  <a href="https://vid-gen.github.io/physics-probe/"><img src="assets/badges/homepage.svg" alt="Project homepage"></a>
  <img src="assets/badges/arxiv.svg" alt="Paper on arXiv">
  <a href="https://huggingface.co/datasets/Agnoto/physics-probe-artifacts"><img src="assets/badges/huggingface.svg" alt="Download the data and trained readouts"></a>
</p>

[Repository layout](#layout) · [Installation](#installation) · [Data and checkpoints](#downloads) · [Evaluation](#evaluation) · [Training](#training)

</div>

<p align="center"><a href="assets/introduction.pdf"><img src="assets/introduction.png" width="100%" alt="Study overview showing the physical targets, models and experiments."></a></p>

<a id="layout"></a>
<a id="experiment-index"></a>

## Repository Layout

The six modules under `code/` probe physical information in frozen foundation models. Choose a module by the question you want to study. Its run guide gives the working directory, environment, inputs and commands.

```text
physics-probe-code/
├── code/
│   ├── visual_properties_layers_scale/  # Object properties, feature layers and model sizes
│   ├── genesis_states_dynamics/         # Observed motion and physical parameters
│   ├── audio_tactile/                   # Sound and touch
│   ├── events_physion_depth/            # Events, future motion and video depth
│   ├── observation_controls/            # Fixed and refitted readouts under changed observations
│   └── interventions_editors/           # Deletion and exchange in frozen representations
├── paco_material_abo_mass/             # PACO material recognition and LTX-2.5 mass prediction on ABO
├── examples/                            # CPU examples with bundled inputs
├── tools/                               # Select and install experiment packages
├── env/                                 # Model and task environments
└── replay/                              # Recompute metrics from experiment outputs
```

| Module and run guide | What you can do | Inputs |
|---|---|---|
| [Visual properties, layers and scale](code/visual_properties_layers_scale/RUN_COMMANDS.md) | Estimate mass, recognize material and compare readouts across layers and backbone sizes | ABO, PACO, Genesis |
| [States and dynamics](code/genesis_states_dynamics/RUN_COMMANDS.md) | Recover position, velocity, motion direction and simulation parameters from video | Genesis |
| [Audio and touch](code/audio_tactile/RUN_COMMANDS.md) | Estimate impact distance or recognize material from sound and touch | RealImpact audio, RCT tactile images |
| [Events, future motion and depth](code/events_physion_depth/RUN_COMMANDS.md) | Judge physical consistency, recognize collisions, predict future motion and evaluate native depth | IntPhys2, SSv2, Physion++, Genesis, Bonn, TUM RGB-D |
| [Observation controls](code/observation_controls/RUN_COMMANDS.md) | Compare fixed and refitted readouts after changes in time order, viewpoint, shape or material | Genesis control sets |
| [Representation interventions](code/interventions_editors/RUN_COMMANDS.md) | Delete or exchange feature components and measure effects on fixed readouts or the [native predictor](code/interventions_editors/native/RUN_COMMANDS_native.md) | Genesis observations, trained heads and editors |

For the full-PACO configurations and the associated LTX mass experiments, use the [PACO material and ABO mass guide](paco_material_abo_mass/code/RUN_COMMANDS.md). To locate a specific published result, look up its figure or table in the [paper-to-code map](PAPER_RESULTS_MAP.md).

<a id="installation"></a>
<a id="first-run"></a>

## Installation

Clone the repository. Run the following commands from its root.

```bash
git clone https://github.com/vid-gen/physics-probe-code.git
cd physics-probe-code
```

**CPU examples.** Create and activate a Python 3.12 environment using the block for your shell, then install the dependencies.

**Linux or macOS**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

```bash
python -m pip install -r requirements.txt
```

**Feature extraction and training.** Choose the environment for your backbone and processing stage. Several modules share an encoder environment.

| Stage | Environment | Main software |
|---|---|---|
| Image and geometry encoders, many readout fits | `diffusion_encoder` | Python 3.10, PyTorch, torchvision |
| Video encoders and generative backbones | `vjepa_probe`, `videoprism_jax`, `cosmos_probe`, `ltx25_probe`, `wow_probe`, `v2f_diffusion` | PyTorch or JAX/Flax, with model-specific libraries |
| Audio and tactile encoders | `audio_enc`, `touch_probe`, `touch_tvl`, `touch_anytouch` | PyTorch, with torchaudio for audio and model-specific packages for touch |
| Genesis simulation and rendering | `genesis_sim2` | Genesis, PyTorch |

For example, create the Linux audio environment with Conda as follows. For another backbone, look up its `conda_env` in the [model catalog](MODEL_SOURCES.csv) and use the CUDA and library versions in the [environment guide](env/README.md).

```bash
PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu124 conda env create -f env/audio_enc/environment.yml
conda activate audio_enc
```

<a id="downloads"></a>

## Data and Checkpoints

| Download | Contents | Used for |
|---|---|---|
| [Genesis main ZIP · 453 MB](https://huggingface.co/datasets/Agnoto/physics-probe-artifacts/resolve/84f95c6052575059138b615a61b519210086d81b/raw-genesis-main-001.zip?download=true) | Videos, target masks, states and grouped splits for 1,332 trajectories | Main Genesis experiments |
| [Genesis control sets](https://huggingface.co/datasets/Agnoto/physics-probe-artifacts/tree/main) | Separate ZIPs for viewpoint, new shape, material and decorrelated friction | The corresponding observation or intervention experiment |
| [ABO images and original masks](ABO_DATA.md) · upload pending | Mass: 16.464 MB; material: 25.002 MB. Frozen experimental images, foreground masks and sample indexes | ABO mass and material experiments |
| [Trained readouts and editors](ARTIFACTS.md) | Fitted task heads and representation edits, packaged by experiment | Evaluation and interventions |
| [Official backbone checkpoints](MODEL_SOURCES.md) | Model sources, revisions, layers and pooling settings | Feature extraction |

To install the inputs for one model, list the available configurations for a task and pass its model ID to the installer. For example, the following commands install the Genesis state and parameter inputs for VGGT.

```bash
python -m pip install huggingface_hub
python tools/prepare_experiment.py genesis-states
python tools/prepare_experiment.py genesis-states --model vggt_1b_frame --install
```

The installer places Genesis samples in `data/genesis/`, splits in `manifests/` and trained heads in `readouts/`. See the [Genesis data layout](GENESIS_DATA.md) to load a video, its mask and its simulated states.

The two ABO packages have been prepared and checked; their Hugging Face upload is pending. Until they appear in the dataset's **Files and versions** tab, use local ZIPs with the `--archive-dir` option described in [ABO data setup](ABO_DATA.md). The mass package preserves all 2,145 manifest rows, including 96 rows with `valid=false`; feature extraction uses the original 2,049 valid samples. The material package contains the final 3,183 images and masks used by the unchanged 94,398-pair manifest. The existing `manifests-001.zip` (45.253 MB) supplies the original manifests when they are not already installed. For other datasets, follow the selected module's data guide.

Place the local ABO ZIPs in `artifacts_download/`, then run the command for your task:

```bash
python -m pip install pandas pyarrow Pillow huggingface_hub
python tools/prepare_abo.py --task mass --archive-dir artifacts_download
python tools/prepare_abo.py --task material --archive-dir artifacts_download
```

<a id="evaluation"></a>

## 1. Evaluation

In the CPU environment, run either example from the repository root.

```bash
python examples/native_readout.py --output-dir outputs/native
python examples/replay_observation_controls.py --output-dir outputs/observation
```

| Entry point | Input → output |
|---|---|
| `native_readout.py` | Apply fitted V-JEPA 2.1 heads to eight bundled feature vectors. Open `outputs/native/predictions.csv` for the friction- and rotation-scene predictions. |
| `replay_observation_controls.py` | Recompute observation-control metrics from bundled per-sample predictions. Open `outputs/observation/comparisons.csv` for individual comparisons and `summary.json` in the same directory for totals. |

To evaluate raw inputs, open the module guide, extract features with the recorded backbone configuration, and apply the fitted head on the supplied test split. For native video depth, run the model's depth head directly using the [depth inference guide](code/events_physion_depth/depth/RUN_COMMANDS_depth.md).

<a id="training"></a>

## 2. Train a Readout

Keep the backbone frozen and train the task head on the released splits. For example, to fit a linear distance readout on AudioMAE features, activate `audio_enc` and complete the **RealImpact data and clip setup** in the [audio guide](code/audio_tactile/RUN_COMMANDS.md). That setup defines `OUTPUT_ROOT` and prepares the audio work directory. Run the following commands.

```bash
cd "$OUTPUT_ROOT/audio_encoder"
python src/ri_extract_audiomae.py --stage extract
python src/ri_distance_probe.py --stage linear --encoders audiomae --probes linear --layers 4 8 12 --out_dir outputs/ri_probe/audiomae_distance
```

The extractor writes the feature arrays to `outputs/ri/` inside the audio work directory. Open `outputs/ri_probe/audiomae_distance/results.csv` for the evaluation scores and `splits.json` in the same directory for the fold assignments. For a visual target, use the [property training commands](code/visual_properties_layers_scale/RUN_COMMANDS.md) or the [Genesis state and parameter commands](code/genesis_states_dynamics/RUN_COMMANDS.md).

## Acknowledgements

We thank the [Genesis](https://github.com/Genesis-Embodied-AI/genesis-world) team for the simulator we used to generate our controlled physical trajectories. We also thank the researchers who released the model weights, code, and datasets used in our experiments. See [Model Sources](MODEL_SOURCES.md) for the checkpoints evaluated in this study.

## Citation

## License
