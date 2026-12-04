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

The index maps each `image_id` to a file under `small/`. The released manifests supply the experiment labels. To repeat the original candidate selection, also download the product listings (`abo-listings.tar`).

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

Use `--task material` for material pairs or `--task all` for both. The builder obtains the frozen manifests from the [project artifacts](https://huggingface.co/datasets/Agnoto/physics-probe-artifacts). If you already downloaded `manifests-001.zip`, pass its containing directory with `--archive-dir`. The builder looks up each official image by its recorded ID.

For mass, the builder derives the SAM 3 prompt from the product category. For material, the builder reads each image's `mask_source` field.

| Material mask source | How the builder obtains the mask |
|---|---|
| `sam3`, `reuse_mass_material` | Run SAM 3 with the category prompt used for the corresponding dataset. |
| `reuse_mass136` | Copy the matching local mass mask if available, or generate it with the mass-task SAM 3 prompt. |
| `floodfill`, `reuse_masks_final` | Apply flood fill to the white background. For `reuse_masks_final`, apply mask cleanup after flood fill. |

We rebuilt 904 direct flood-fill masks and 16 masks from the earlier `final/` set. All 920 matched the material experiment masks pixel for pixel. For the 402 images that reused a mass mask, we compared the archived mass and material PNGs. Each pair was byte-identical.

| Task | Local inputs for feature extraction |
|---|---|
| Mass | `data/ABO_derived/mass136_dataset/<category>/<image_id>/` |
| Material | `data/ABO_derived/material_pair/<image_id>/` |

Each sample directory contains an image and its foreground mask. The Parquet files in `code/visual_properties_layers_scale/probe_repo/data/manifests/` determine the labels, splits, and pairs used downstream. Run `--check-only` on the task you prepared to check image and mask dimensions, binary mask values, and manifest entries. For material, it also checks pair membership and labels.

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

Continue with the [visual-property extraction and readout commands](code/visual_properties_layers_scale/RUN_COMMANDS.md) or the [LTX ABO and PACO experiment commands](paco_material_abo_mass/code/RUN_COMMANDS.md).

## Attribution

Amazon.com, Inc. or its affiliates provide the source images used in the ABO experiments. The [official Amazon Berkeley Objects dataset](https://amazon-berkeley-objects.s3.amazonaws.com/index.html) distributes these images under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
