<div align="center">

# What Do Foundation Models Know About Physics?

**Probing physical information, observation dependence, and prediction dependence in frozen foundation models.**

English | [简体中文](docs/i18n/README_zh.md)

<p>
  <img src="assets/badges/homepage.svg" alt="Homepage — link forthcoming">
  <img src="assets/badges/arxiv.svg" alt="arXiv — link forthcoming">
  <img src="assets/badges/huggingface.svg" alt="Hugging Face — link forthcoming">
</p>

Homepage, paper, and artifact links will be added here when available.

[Quick Start](#quick-start) · [Experiments](#experiments) · [Data and Models](#data-and-models) · [Documentation](#documentation)

</div>

This repository accompanies *What Do Foundation Models Know About Physics?*
It provides feature extraction, readout training, evaluation, and representation-editing code, together with experimental records for reproducing the reported results.

<p align="center">
  <a href="assets/introduction.pdf">
    <img src="assets/introduction.png" width="100%" alt="Overview of the evaluated model families and physical tasks: reading, transferring, and using physical information.">
  </a>
</p>

We study four questions:

- **What can be read out?** Recover object properties, physical states, and dynamical parameters from frozen features.
- **Which observations matter?** Vary temporal order, viewpoint, shape, and material, and compare fixed and refitted readouts.
- **What supports events and future states?** Evaluate physical-consistency judgments, collisions, future motion, and native depth.
- **Do edits change predictions?** Delete or exchange variable-associated components and measure their effects on fixed readouts and native predictions.

## Quick Start

The two bundled examples run on CPU with **Python 3.12–3.14 and NumPy**. Their input files are included in the repository.

```bash
git clone https://github.com/vid-gen/physics-probe-code.git
cd physics-probe-code
```

### Linux / macOS

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-demo.txt
.venv/bin/python examples/native_readout.py --output-dir outputs/native
.venv/bin/python examples/replay_observation_controls.py --output-dir outputs/observation
```

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-demo.txt
.\.venv\Scripts\python.exe examples/native_readout.py --output-dir outputs/native
.\.venv\Scripts\python.exe examples/replay_observation_controls.py --output-dir outputs/observation
```

| Example | What it runs | Output |
|---|---|---|
| Native readout | Applies the released friction and rotation readouts to saved features from eight held-out examples | Predictions and a comparison summary |
| Observation controls | Recomputes regression and classification metrics from released per-sample predictions | Table 19 and Figure 5 comparisons |

Both examples write CSV/JSON results to `outputs/` and report whether the numerical comparisons pass.
Expected results are eight matching readout predictions and 648 matching Table 19 cells. Figure 5 retains three documented last-digit differences; see [validation results](VALIDATION.md).

The first example runs the trained readout stage on saved features; the second recomputes metrics from saved predictions. For raw-input feature extraction and native-predictor inference, follow the experiment guides below.

To run the example tests:

```bash
# Linux / macOS
.venv/bin/python -m unittest discover -s tests -v
```

```powershell
# Windows PowerShell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Local execution has been tested on Windows with Python 3.14.7 and NumPy 2.5.3. The included GitHub Actions workflow also targets Windows and Ubuntu with Python 3.12 and 3.14.

## Experiments

Each area provides its own environment and step-by-step commands. Full feature extraction and training use the recorded Linux/GPU environments under [`env/`](env/README.md).

| Area | Main tasks | Guide |
|---|---|---|
| Visual properties and readout design | Mass, material, layer depth, model scale, linear and MLP readouts | [Commands](code/visual_properties_layers_scale/RUN_COMMANDS.md) |
| Physical states and dynamics | Genesis states, velocities, motion direction, and physical parameters | [Commands](code/genesis_states_dynamics/RUN_COMMANDS.md) |
| Audio and touch | RealImpact audio and RCT tactile readouts | [Commands](code/audio_tactile/RUN_COMMANDS.md) |
| Events, future states, and depth | IntPhys2, collision recognition, Physion++, future motion, and native depth | [Commands](code/events_physion_depth/RUN_COMMANDS.md) |
| Observation controls | Temporal, viewpoint, shape, and material changes; fixed and refitted readouts | [Commands](code/observation_controls/RUN_COMMANDS.md) |
| Representation interventions | Pooled-feature deletion/exchange and native V-JEPA 2.1 interventions | [Pooled](code/interventions_editors/RUN_COMMANDS.md) · [Native](code/interventions_editors/native/RUN_COMMANDS_native.md) |
| Full-PACO supplement | VideoMAEv2, VideoPrism, LTX-2.5, and MiniMax-H3 | [Commands](supplement_full_paco_20261112/code/RUN_COMMANDS.md) |

## Data and Models

The code includes the small CPU examples. The **companion artifact ZIPs** contain trained readouts, intervention editors, predictions, sample/split manifests, and retained feature records for the full experiments. Follow [artifact installation](ARTIFACTS.md) to place them in the repository tree.

The full artifact tree uses distinct `vitg` and `vitG` model paths and requires a **case-sensitive Linux filesystem**. The bundled CPU examples work independently of that installation.

For new-input inference or retraining:

1. Prepare the corresponding dataset and splits using the area's experiment guide.
2. Obtain the backbone from its official source and use the recorded configuration in [model sources](MODEL_SOURCES.md).
3. Install the area's environment, extract features, and run the readout or intervention commands.

Raw dataset media and third-party backbone weights are obtained separately. Public hosting for the companion artifacts is being prepared. Available weights and instructions for rebuilding unsaved readouts or preprocessing components are documented in [rebuild guidance](DELETED_MATERIALS_AND_REBUILD.md).

## Repository Layout

```text
physics-probe-code/
├── examples/             # Small CPU examples and their input data
├── code/                 # Extraction, training, evaluation, and plotting
├── env/                  # Recorded experiment environments
├── model_loading/        # Backbone configurations and loaders
├── readouts/             # Trained heads and selection records
├── editors/              # Representation-editing parameters
├── predictions/          # Predictions and retained feature records
├── manifests/            # Samples, splits, pairs, and generation settings
├── replay/               # Scripts that recompute experimental results
└── supplement_full_paco_20261112/
```

The artifact directories are populated by the companion ZIPs.

## Documentation

- [Full experiment setup](docs/full_release.md): environments, paths, data preparation, and replay commands.
- [Paper results map](PAPER_RESULTS_MAP.md): reported results and their corresponding experiment records.
- [Model sources](MODEL_SOURCES.md): backbone configurations, source repositories, revisions, and model-specific terms.
- [Validation results](VALIDATION.md): the commands and numerical comparisons executed locally.
- [Rebuild guidance](DELETED_MATERIALS_AND_REBUILD.md): deleted intermediate features and unsaved components.

## Acknowledgements

## Citation

## License
