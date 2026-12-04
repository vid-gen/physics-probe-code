# Rebuild the ABO experiment inputs

The mass and material experiments use product images from Amazon Berkeley Objects (ABO). The released manifests identify the images, labels, and evaluation splits. The commands below use the official images to build the inputs and foreground masks on your machine.

| To reproduce | Manifest used by the experiment |
|---|---|
| Mass estimation | `abo_mass136.parquet` lists 2,145 candidate images. The `valid` flag selects the 2,049 used for feature extraction. |
| Material recognition | `material_pair_abo.parquet` identifies 3,183 images. `material_pair_abo_pairs.parquet` defines 94,398 same- and different-material pairs and their evaluation assignments. |

## 1. Obtain the original images

Download `abo-images-small.tar` (3 GB) from the [official ABO download page](https://amazon-berkeley-objects.s3.amazonaws.com/index.html). This archive contains both the downscaled catalog images and their index. Extract it so that the following two paths exist.

```text
ABO/
└── images/
    ├── metadata/images.csv.gz
    └── small/
```

The index maps each `image_id` to a file under `small/`. The frozen manifests already contain the experiment labels. The product listings are useful if you also want to explore the original candidate-selection procedure.

## 2. Install the build environment

From the repository root, run:

```bash
python -m pip install -r requirements-abo.txt
```

Obtain access to the [official SAM 3 checkpoint](https://huggingface.co/facebook/sam3), sign in to Hugging Face, and download it once:

```bash
hf auth login
hf download facebook/sam3 --local-dir /path/to/sam3
```

## 3. Build the task you want

Replace the two paths below with your ABO and SAM 3 directories. For mass estimation, run:

```bash
python tools/prepare_abo.py --task mass --abo-root /path/to/ABO --sam3-model /path/to/sam3 --device cuda
```

Use `--task material` for material pairs or `--task all` for both. The builder obtains the frozen manifests from the [project artifacts](https://huggingface.co/datasets/Agnoto/physics-probe-artifacts). If you already downloaded `manifests-001.zip`, pass its containing directory with `--archive-dir`. It looks up each image by its recorded ID. The mass task uses SAM 3. The material task follows each sample’s recorded mask source, including SAM 3, white-background flood fill, and masks from earlier selection steps.

| Task | Local inputs for feature extraction |
|---|---|
| Mass | `data/ABO_derived/mass136_dataset/<category>/<image_id>/` |
| Material | `data/ABO_derived/material_pair/<image_id>/` |

Each sample directory contains an image and its foreground mask. The Parquet files in `code/visual_properties_layers_scale/probe_repo/data/manifests/` determine the labels, splits, and pairs used downstream. To check an existing build, select the task you have prepared:

```bash
python tools/prepare_abo.py --task mass --check-only
```

## 4. Run the probe

For the Linux feature-extraction commands, set the checkout, backbone, and output locations before loading the experiment environment:

```bash
export DATA_ROOT="$PWD"
export MASS_PROBE_ROOT="$DATA_ROOT"
export MODEL_ROOT=/path/to/models
export OUTPUT_ROOT=/path/to/run
source code/visual_properties_layers_scale/env.sh
```

Continue with the [visual-property extraction and readout commands](code/visual_properties_layers_scale/RUN_COMMANDS.md) or the [LTX ABO and PACO experiment commands](paco_material_abo_mass/code/RUN_COMMANDS.md). The original ABO images are credited to Amazon.com, Inc. or its affiliates. See the [official dataset page](https://amazon-berkeley-objects.s3.amazonaws.com/index.html) for attribution and terms.
