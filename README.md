<div align="center">

# What Do Foundation Models Know About Physics?

**Reading physical information from frozen models and testing how they use it for prediction.**

English | [简体中文](docs/i18n/README_zh.md)

<p>
  <img src="assets/badges/homepage.svg" alt="Homepage (forthcoming)">
  <img src="assets/badges/arxiv.svg" alt="arXiv (forthcoming)">
  <a href="https://huggingface.co/datasets/Agnoto/physics-probe-artifacts"><img src="assets/badges/huggingface.svg" alt="Download the data and trained readouts"></a>
</p>

[First CPU run](#first-run) · [Reproduce DINOv3 on Table 5](#dinov3-future) · [Find another experiment](#experiment-index)

</div>

<p align="center"><a href="assets/introduction.pdf"><img src="assets/introduction.png" width="100%" alt="Study overview showing the physical targets, models and experiments."></a></p>

To try the code on a laptop, start with the CPU example. To reproduce a result from the paper, choose the **table column and model configuration**. For example, the DINOv3 row of Table 5 contains IntPhys2 event judgments, SSv2 collision recognition and Genesis future motion. The walkthrough below reproduces its three Genesis columns from video.

<a id="first-run"></a>

## First run on a new computer

Install [Git](https://git-scm.com/downloads) and [Python 3.12](https://www.python.org/downloads/). Open a terminal in the folder where you want to keep the project. Run each command from top to bottom. All later steps start in the cloned repository.

```sh
git clone https://github.com/vid-gen/physics-probe-code.git
cd physics-probe-code
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe examples/native_readout.py --output-dir outputs/native
```

**Linux or macOS**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python examples/native_readout.py --output-dir outputs/native
```

Open `outputs/native/predictions.csv`. It contains four friction-scene and four rotation-scene predictions from a released V-JEPA 2.1 readout applied to stored predicted-token features. The terminal should print **PASSED: 8 predictions**. This checks installation and readout inference using files included in Git.

For a CPU check against a complete paper table, use the same interpreter to run `examples/replay_observation_controls.py --output-dir outputs/observation`. It scores bundled test predictions. Open `outputs/observation/summary.json` for the 648 matching Table 19 entries and `comparisons.csv` for the individual comparisons. Figure 5 has three documented last-digit differences.

<a id="dinov3-future"></a>

## Worked example · DINOv3 future motion in Table 5

**Question.** Given the visible part of a Genesis video, how well can a fixed readout of DINOv3 ViT-L/16 predict future displacement, angular velocity and accumulated rotation? This run computes DINOv3 features from the raw observations, applies the nine released heads (three targets × three grouped splits), and scores the held-out episodes with test R².

**1. Create a GPU environment.** Start in the repository root. The example below uses Python 3.12 and a BF16-capable NVIDIA GPU. On Windows PowerShell run the first block. On Linux run the second.

```powershell
py -3.12 -m venv .venv-dino
.\.venv-dino\Scripts\Activate.ps1
```

```sh
python3.12 -m venv .venv-dino
source .venv-dino/bin/activate
```

In the activated environment, run the following. The CUDA 13.0 wheel pair works with an RTX 5090 and a compatible driver. For a different NVIDIA driver, use a matching torch/torchvision pair from the [PyTorch installer](https://pytorch.org/get-started/locally/).

```sh
python -m pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements-dinov3-future.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
```

Both checks should print `True` for the GPU run. If PowerShell blocks activation, use `.\.venv-dino\Scripts\python.exe` and `.\.venv-dino\Scripts\hf.exe` in place of `python` and `hf` below.

**2. Get the experiment inputs.** This command downloads and unpacks **488.5 MB** in two ZIPs. The Genesis main archive includes videos, masks, ground truth and test splits. The intervention readout archive contains the fixed future heads shared with this experiment. To see the file names and sizes before downloading, omit `--install`.

```sh
python tools/prepare_experiment.py genesis-future --model dinov3_vitl16 --install
```

**3. Get the frozen backbone.** Request access on the [official DINOv3 ViT-L/16 model page](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m). Once approved, sign in with that account and download the config and weights (about 1.21 GB). The revision is the equivalent-weight revision recorded in the model catalog.

```sh
hf auth login
hf download facebook/dinov3-vitl16-pretrain-lvd1689m config.json model.safetensors --revision ea8dc2863c51be0a264bab82070e3e8836b02d51 --local-dir models/dinov3-vitl16
```

**4. Run and check the result.** The three targets together use 164 distinct test clips across the three splits. The extractor reuses completed clips when you rerun the same command.

```sh
python tools/reproduce_dinov3_future.py run --weights models/dinov3-vitl16 --device cuda
```

| Look in `outputs/dinov3-future/` | What to check |
|---|---|
| `metrics.csv` | Each target has three split R² scores and one `mean` row. The published means are **0.535** for displacement, **0.058** for angular velocity and **0.104** for accumulated rotation. |
| `predictions.csv` | One ground truth and one predicted value per episode, target and split. Episodes shared across test splits appear once per split. |
| `features/` | Pooled DINOv3 features, one file per clip. After extraction, `python tools/reproduce_dinov3_future.py score` reruns the fixed heads on CPU using these files. |

A fresh run on Windows with an RTX 5090 generated **356 test predictions**. Mean test R² was **0.534221, 0.059733 and 0.105285** for displacement, angular velocity and signed accumulated rotation. The corresponding original means before rounding were **0.534700, 0.058499 and 0.104060**. The largest absolute difference between runs was about **0.00124**.

For a short check of the backbone and data before the full run, use `python tools/reproduce_dinov3_future.py extract --weights models/dinov3-vitl16 --device cuda --limit 1`. To reproduce just one column, add `--target displacement --output outputs/dino-displacement` to the full run. Available targets are `displacement`, `angular-velocity`, and `rotation`.

<a id="experiment-index"></a>

## Find another experiment

Choose the scientific question first. The **package selector** lists the configurations available for a task and can install the corresponding ZIPs. For instance, these two commands list the Genesis state models and preview the IntPhys2 parts required by LTX-2.5. Add `--install` to the second to download them. Online installation uses `huggingface_hub` (`python -m pip install huggingface_hub`). Use `--archive-dir <folder>` with previously downloaded ZIPs.

```sh
python tools/prepare_experiment.py genesis-states
python tools/prepare_experiment.py intphys2 --model ltx25_22b
```

| Paper result | Inputs and package selector task | How to run the experiment |
|---|---|---|
| Object mass / material (Table 2) | ABO / PACO media. Use the paper-to-code map for the selected head. `single-image` and `property-layers` cover the original and all-layer runs. For the supplement, choose `full-paco` for material, `abo-mass-unified` for LTX Table 2 mass or `abo-mass-layers` for its layer comparison | [Visual property readouts](code/visual_properties_layers_scale/RUN_COMMANDS.md) · [Full-PACO configurations](supplement_full_paco_20261112/code/RUN_COMMANDS.md) |
| Observed states / physical parameters (Tables 3, 14), motion direction (Table 15) | Genesis, `genesis-states` or `genesis-direction` | [Extraction and readout by model](code/genesis_states_dynamics/RUN_COMMANDS.md) |
| Sound / touch (Table 4) | RealImpact / RCT, `audio-touch` | [Audio and tactile pipelines](code/audio_tactile/RUN_COMMANDS.md) |
| Event judgments / collisions / future motion (Table 5) | IntPhys2 `intphys2`, SSv2 `collision`, Genesis `genesis-future` | [Events §1–2 and future states §3](code/events_physion_depth/RUN_COMMANDS.md) |
| Temporal, viewpoint, shape or material changes (Fig. 5, Table 19) | Genesis, `temporal-controls`, `viewpoint-controls`, `shape-controls`, `material-controls` | [Fixed and refitted readouts](code/observation_controls/RUN_COMMANDS.md) |
| Layers and backbone scale (Figs. 3–4) | ABO, PACO or Genesis for the selected target. `genesis-friction-scale` covers the Genesis friction trajectories | [Layer and scale runs](code/visual_properties_layers_scale/RUN_COMMANDS.md) |
| Deleting / exchanging features (Fig. 6, Tables 21–22) | Genesis, `pooled-edits`, `native-edits` or `native-edits-decorrelated` | [Fixed future heads](code/interventions_editors/RUN_COMMANDS.md) · [V-JEPA native predictor](code/interventions_editors/native/RUN_COMMANDS_native.md) |
| Physion++ mass / speed or native depth | Physion++ `physion`; Bonn / TUM RGB-D `native-depth` | [Physion++](code/events_physion_depth/RUN_COMMANDS.md) · [Native depth](code/events_physion_depth/depth/RUN_COMMANDS_depth.md) |

For these research pipelines, open the guide in the last column for the extraction script, working directory, training or evaluation command, and expected files. The DINOv3 `run` command above is specific to that backbone. For another model, look up `official_entry`, `exact_revision` and `conda_env` in [the model catalog](MODEL_SOURCES.csv), then use the corresponding [recorded Linux GPU environment](env/README.md). Use the Linux filesystem for multi-model archives with case-sensitive configuration names. The artifact release supplies Genesis inputs. Other benchmark media come from their original datasets.

[Package contents](ARTIFACTS.md) · [Paper-to-code map](PAPER_RESULTS_MAP.md) · [Genesis sample layout](GENESIS_DATA.md) · [Rebuild missing heads or preprocessing](DELETED_MATERIALS_AND_REBUILD.md) · [Recorded validation](VALIDATION.md)

## Acknowledgements

## Citation

## License
