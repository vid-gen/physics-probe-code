# ABO experiment inputs

The ABO packages preserve the images and object masks used for feature pooling in the original experiments. The installer uses the frozen sample, split, and pair manifests already supplied in `manifests-001.zip`.

**Availability:** the two ABO ZIPs are prepared for the [artifact repository](https://huggingface.co/datasets/Agnoto/physics-probe-artifacts/tree/main). Until they appear in its file list, install locally supplied copies with `--archive-dir`. The existing manifest package can already be downloaded.

| Package | Compressed size | Contents | Download when |
|---|---:|---|---|
| `raw-abo-mass-001.zip` | 16.464 MB | 2,145 original images and masks; the frozen `valid` flag selects 2,049 samples | Running ABO mass extraction, including layer/scale comparisons and LTX-2.5 |
| `raw-abo-material-001.zip` | 25.002 MB | 3,183 final selected images and masks | Running the ABO material-pair experiments |
| `manifests-001.zip` | 45.253 MB | Original sample IDs, labels, splits, material pairs, and experiment configurations | Required by either ABO task; reusable across tasks |

The material package covers the 3,183 images referenced by the original 94,398-row pair table. Earlier segmentation attempts outside that final selection are omitted. The mass package retains all 2,145 manifest rows, including the 96 excluded by `valid`, so the original selection remains explicit. Both image sets contain unique image IDs.

## Install and check

Run from the repository root in a Python environment with the following dependencies:

```bash
python -m pip install pandas pyarrow Pillow huggingface_hub
python tools/prepare_abo.py --task mass --archive-dir /path/to/abo-zips
```

Use `--task material` for ABO material pairs, or `--task all` for both. The tool reuses ZIPs in that directory, downloads any missing required packages, installs them, and checks image/mask dimensions, binary masks, labels, sample membership, and material-pair references. Existing identical files can be reused; conflicting files cause installation to stop.

To install both sets from local ZIPs:

```bash
python tools/prepare_abo.py --task all --archive-dir /path/to/abo-zips
```

Place the two raw-data ZIPs in that directory. After the ABO ZIPs are published on Hugging Face, omitting `--archive-dir` downloads them to `artifacts_download/`. The tool fetches `manifests-001.zip` if it is missing. To check an installed dataset again:

```bash
python tools/prepare_abo.py --task all --check-only
```

## Installed layout

```text
data/ABO_derived/
├── mass136_dataset/
│   ├── samples.csv
│   ├── SOURCE.md
│   └── <category>/<image_id>/{orig.jpg,mask.png}
└── material_pair/
    ├── samples.csv
    ├── SOURCE.md
    └── <image_id>/{orig.jpg,mask.png}
```

`samples.csv` is a readable index of the original labels and assignments. Extraction and readout code continues to use the frozen Parquet manifests in `code/visual_properties_layers_scale/probe_repo/data/manifests/`: `abo_mass136.parquet`, `material_pair_abo.parquet`, and `material_pair_abo_pairs.parquet`. Keep the supplied material invalid-instance unions for the corresponding evaluations.

For the Linux/GPU extraction commands, `DATA_ROOT` is the directory **containing** `data/ABO_derived`, normally this checkout. Set `MODEL_ROOT` to the downloaded backbone directory and `OUTPUT_ROOT` to your run directory before sourcing the module environment:

```bash
export DATA_ROOT="$PWD"
export MASS_PROBE_ROOT="$DATA_ROOT"
export MODEL_ROOT=/path/to/models
export OUTPUT_ROOT=/path/to/run
source code/visual_properties_layers_scale/env.sh
```

Continue with the [visual-property commands](code/visual_properties_layers_scale/RUN_COMMANDS.md) or [PACO and LTX ABO commands](paco_material_abo_mass/code/RUN_COMMANDS.md). PACO images and annotations are a separate input. Backbone weights, extracted features, and trained readouts are obtained or generated as described by the selected workflow.

## Construction history and attribution

The saved masks supply the exact object regions used by the experiment's pooling code. Some original construction helpers for label processing, mass-set construction, and SAM3 segmentation remain unavailable. The supplied inputs support extraction from the saved experimental dataset; rebuilding that dataset from the full upstream ABO collection still requires those helpers. The legacy `23_material_pair_build_abo.py --stage all` command is therefore outside the installation workflow above.

Source images come from the Amazon Berkeley Objects `images-small` release (maximum side 256 pixels). Image credit: Amazon.com, Inc. or its affiliates. See the [official ABO attribution and dataset page](https://amazon-berkeley-objects.s3.amazonaws.com/index.html) and its [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/). Original image bytes are preserved; sample selection, masks, and experiment indexes are derived annotations. Each ZIP includes its source notice.
