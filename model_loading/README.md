# Model loading checks

This directory verifies that the third-party backbones listed in `../MODEL_SOURCES.csv` can be
obtained and instantiated with the loading configuration used in the paper.

| File | Purpose |
|---|---|
| `common.py` | Weight locators (`hf:`, `model_root:`), strict key-match helper, record writer. |
| `load_check.py` | For each backbone: builds the model as in our feature extractors, loads the weights with a key-by-key check, runs one forward pass on a tiny random input and records output shapes and statistics. |
| `configs/<area>.json` | Loading configuration per backbone (weights, dtype, input size/frames/sample rate, preprocessing, layers, pooling, feature-extraction code). |
| `loaders/<area>.py` | Model construction for the load check; mirrors the construction code of the released feature extractors (the source file is named in each loader). |
| `load_records/<model_key>.json` | Result of the load check; `load_records/SUMMARY.md` tabulates all of them. |
| `tools/` | Helpers to rebuild derived weight files (e.g. the vision-only Qwen3-VL tensors). |

Areas: `image_geometry`, `video`, `generative`, `audio`, `tactile`.

## Environment variables

- `MODEL_ROOT`: directory under which `model_root:<path>` locators are resolved (download the files from
  the `official_entry` of `MODEL_SOURCES.csv` and keep the relative paths).
- `HF_HUB_CACHE_DIRS`: colon-separated Hugging Face hub cache directories searched for `hf:` locators
  (default: `HF_HUB_CACHE` or `~/.cache/huggingface/hub`). With `HF_HUB_OFFLINE=1` nothing is downloaded;
  otherwise missing files are fetched with `huggingface_hub` at the pinned revision (gated models require
  accepting their terms on the Hub).
- Third-party repositories are not shipped. Loaders that need one read its location from an environment
  variable named in the config (`third_party_repo.env`, e.g. `VJEPA2_REPO`, `VIDEOMAEV2_REPO`); clone the
  repository at the commit given in `MODEL_SOURCES.csv`.

## Third-party code used by the loaders

Clone each repository at the listed commit and point the variable at the checkout:

| Variable | Repository @ commit | Used for |
|---|---|---|
| `VJEPA2_REPO` | https://github.com/facebookresearch/vjepa2 @ 204698b45b3712590f06245fbfba32d3be539812 | V-JEPA 2.1 encoders and predictor (`app/vjepa_2_1`) |
| `VIDEOMAEV2_REPO` | https://github.com/OpenGVLab/VideoMAEv2 @ 29eab1e8a588d1b3ec0cdec7b03a86cca491b74b | VideoMAEv2 (`models/modeling_finetune.py`) |
| `VGGT_REPO` | https://github.com/facebookresearch/vggt @ a288dd0f14786c93483e45524328726ab7b1b4ce | VGGT-1B |
| `MOGE_REPO` (+ optional `MOGE_PYLIB` with utils3d==0.1.3, einops==0.8.2) | https://github.com/microsoft/MoGe @ 74fbce054ebed49800de42d0ad0e83495065719a | MoGe-2 |
| `VDA_REPO` (+ optional `VDA_PYLIB` with einops==0.4.1, easydict) | https://github.com/DepthAnything/Video-Depth-Anything @ 4f5ae23172ba60fd7bc11ef671cca678842c7072 | Video Depth Anything |
| `SPARSH_REPO` | https://github.com/facebookresearch/sparsh @ fee6a05a97330eca014b59c71ac41596fe3974a7 | SPARSH encoders |
| `JEPA_REPO` | https://github.com/facebookresearch/jepa @ 51c59d518fc63c08464af6de585f78ac0c7ed4d5 | V-JEPA 1 (tactile control) |
| `UNITOUCH_REPO` | https://github.com/cfeng16/UniTouch @ 15511cc9cde376cc51178b81c8c3c79d2a08ad5e | UniTouch |
| `ANYTOUCH_REPO` | https://github.com/GeWu-Lab/AnyTouch @ 9c43a1a6eb38d904fd767712eb9dcb2d98b8d56b | AnyTouch |
| `BEATS_CODE_DIR` | https://github.com/microsoft/unilm (directory `beats/`; commit not recorded) | BEATs |

pip-installed code (versions in `../env/`): `transformers`, `diffusers` (FLUX.1-schnell, MiniMax-H3, WoW-1, Cosmos-Predict2.5),
`ltx-core`/`ltx-pipelines` from https://github.com/Lightricks/LTX-2 @ be6d6d0a69d11a0a399c462ed92606692e5f8697 (LTX-2.5),
`videoprism` from https://github.com/google-deepmind/videoprism @ 0f9f868a8bf433907d065e417f6a17fd736cee5d, and the TVL / T3 code listed in `MODEL_SOURCES.csv`.

## Usage

```bash
export MODEL_ROOT=/path/to/model_root HF_HUB_CACHE_DIRS=/path/to/hf/hub HF_HUB_OFFLINE=1
# load checks, one area at a time, inside the conda environment listed for the model (../env/)
python load_check.py --area video --device cpu --threads 16
python load_check.py --area video --models vjepa21_vitl --device cuda
```

Load checks were run on CPU (batch jobs, 8-16 threads) unless a record says otherwise; inputs are
uniform random tensors with a fixed seed, so the recorded statistics are a reproducible fingerprint
of the weights and code path. Reduced-precision (bfloat16) CPU runs are not bit-stable across thread counts: rerunning the LTX-2.5 check with 16 instead of 4 threads changed the recorded means/stds in the fourth significant digit. `status` is `ok` when the key check passed and the
forward pass finished with finite outputs, `loaded_with_key_mismatch` when keys differ, and `error`
otherwise (the record contains the exception).
