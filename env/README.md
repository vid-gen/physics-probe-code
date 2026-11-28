# Software environments

Each subdirectory is one conda environment that ran released code. Files:

- `environment.yml`: `conda env export --no-builds` (the machine-specific `prefix:` line removed).
- `requirements.txt`: `pip freeze --all`. Packages that conda installed appear as comments (see `environment.yml`); packages that were installed from a local clone are replaced by the public repository at the same commit, marked by a comment.
- `versions.json`: Python and key package versions, the CUDA version torch was built with (`torch_cuda`) and the cuDNN version reported by torch.

The environments were exported on 2026-11-26 from the cluster that produced the results (Linux x86_64, NVIDIA H100 GPUs); package versions are those installed at export time. Recreate with `conda env create -f <env>/environment.yml` (or a fresh Python of the listed version plus `pip install -r <env>/requirements.txt`; PyTorch wheels come from the matching `https://download.pytorch.org/whl/cu<ver>` index).

## Entry-script category -> environment

| Environment | Used for |
|---|---|
| `audio_enc` | Audio feature extraction (BEATs, AudioMAE, AST, Whisper-large-v3, Qwen2.5-Omni audio encoder) and all audio readouts |
| `cosmos_probe` | Cosmos-Predict2.5-2B feature extraction |
| `diffusion_encoder` | Image-encoder and geometry/segmentation feature extraction (DINOv3, MAE, SigLIP 2, Video Depth Anything incl. native depth, MoGe-2, VGGT, SAM3); most readout training/evaluation, selection and summary scripts (Genesis, ABO/PACO, layer-wise, observation controls, interventions) |
| `genesis_sim2` | Genesis physics simulation and rendering of the synthetic video datasets (genesis-world) |
| `ltx25` | Tooling only: provides the ffmpeg binary used to encode rendered Genesis material videos |
| `ltx25_probe` | LTX-2.5 feature extraction (ltx-core / ltx-pipelines from the official LTX-2 repository at a pinned commit) |
| `touch_anytouch` | UniTouch and AnyTouch feature extraction |
| `touch_probe` | Tactile feature extraction (SPARSH family, T3, image DINOv2/MAE/I-JEPA and V-JEPA 1 controls, random SPARSH) and all tactile evaluation |
| `touch_tvl` | TVL feature extraction (timm 0.9.7 as required by the TVL code) |
| `v2f_diffusion` | FLUX.1-schnell and MiniMax-H3 feature extraction (incl. the full-PACO MiniMax-H3 rerun) |
| `videoprism_jax` | VideoPrism feature extraction (JAX/flax; official videoprism package at a pinned commit) |
| `vjepa_probe` | Video-encoder feature extraction for V-JEPA 2, V-JEPA 2.1 (incl. native predictor analyses), VideoMAEv2 and the Qwen3-VL vision tower (Genesis, IntPhys2, SSv2, Physion++, single-image ABO/PACO); some readout scripts of the video-encoder experiments |
| `wow_probe` | WoW-1-Wan-1.3B feature extraction (and the key-renaming conversion to the diffusers layout) |

The per-entry-point environment is also given in each `code/<area>/RUN_COMMANDS.md` and, for feature extractors, in the `conda_env` column of `MODEL_SOURCES.csv`.

Notes:

- Parts of the audio and tactile pipelines were first run on another cluster in Python virtual environments with the same key package versions; the corresponding results were re-checked in `audio_enc` and `touch_probe`/`touch_tvl`/`touch_anytouch` before release.
- `vjepa_probe`, `diffusion_encoder`, `v2f_diffusion`, `cosmos_probe`, `wow_probe` and `genesis_sim2` share the same base stack (Python 3.10, torch 2.6.0+cu124) and differ in model-specific packages.

## Key versions

| Environment | python | torch | torch_cuda | cudnn | torchvision | transformers | diffusers | timm | numpy | jax | flax |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `audio_enc` | 3.10.12 | 2.6.0+cu124 | 12.4 | 90100 | 0.21.0+cu124 | 4.57.6 |  | 1.0.30 | 2.2.6 |  |  |
| `cosmos_probe` | 3.10.21 | 2.6.0+cu124 | 12.4 | 90100 | 0.21.0+cu124 | 5.15.1 | 0.40.0 |  | 2.2.6 |  |  |
| `diffusion_encoder` | 3.10.21 | 2.6.0+cu124 | 12.4 | 90100 | 0.21.0+cu124 | 5.15.1 | 0.40.0 |  | 2.2.6 |  |  |
| `genesis_sim2` | 3.10.21 | 2.6.0+cu124 | 12.4 | 90100 | 0.21.0+cu124 | 5.15.1 | 0.40.0 |  | 2.2.6 |  |  |
| `ltx25` | 3.12.16 | 2.13.0+cu132 | 13.2 | 92400 | 0.28.0+cu132 | 5.14.1 |  |  | 2.5.4 |  |  |
| `ltx25_probe` | 3.12.15 | 2.11.0+cu130 | 13.0 | 91900 | 0.26.0+cu130 | 5.14.1 |  | 1.0.30 | 2.5.2 |  |  |
| `touch_anytouch` | 3.11.17 | 2.6.0+cu124 | 12.4 | 90100 | 0.21.0+cu124 | 4.42.3 |  | 1.0.3 | 1.26.4 |  |  |
| `touch_probe` | 3.11.17 | 2.11.0+cu128 | 12.8 | 91900 | 0.26.0+cu128 | 5.17.0 |  | 1.0.30 | 2.4.6 |  |  |
| `touch_tvl` | 3.11.17 | 2.11.0+cu128 | 12.8 | 91900 | 0.26.0+cu128 | 5.17.0 |  | 0.9.7 | 2.4.6 |  |  |
| `v2f_diffusion` | 3.10.21 | 2.6.0+cu124 | 12.4 | 90100 | 0.21.0+cu124 | 5.15.1 | 0.40.0 | 1.0.30 | 2.2.6 |  |  |
| `videoprism_jax` | 3.11.17 | 2.11.0+cu128 | 12.8 | 91900 | 0.26.0+cu128 |  |  |  | 2.4.6 | 0.10.2 | 0.12.8 |
| `vjepa_probe` | 3.10.21 | 2.6.0+cu124 | 12.4 | 90100 | 0.21.0+cu124 | 5.15.1 | 0.40.0 | 1.0.30 | 2.2.6 |  |  |
| `wow_probe` | 3.10.21 | 2.6.0+cu124 | 12.4 | 90100 | 0.21.0+cu124 | 5.15.1 | 0.40.0 |  | 2.2.6 |  |  |
