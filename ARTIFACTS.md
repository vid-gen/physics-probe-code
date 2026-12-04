# Download data for one experiment

The [artifact release](https://huggingface.co/datasets/Agnoto/physics-probe-artifacts/tree/main) organizes inputs and trained components into independently downloadable archives. The repository catalogs also list two prepared ABO input packages whose Hugging Face upload is pending; their local installation is described below. The package selector downloads published packages from a single dataset commit and reports its ID. To repeat a download, pass that ID to `tools/prepare_experiment.py` with `--revision` and use the matching repository catalogs.

## Start with the paper task

Run from the repository root. The first command lists tasks. The second lists the exact model configurations with future-state heads. The third previews the two packages for DINOv3 ViT-L/16.

```sh
python tools/prepare_experiment.py
python tools/prepare_experiment.py genesis-future
python tools/prepare_experiment.py genesis-future --model dinov3_vitl16
```

For Table 5 Genesis future states the main ZIP supplies videos, masks, labels and test assignments. Its `metadata/genesis_main_manifest.csv` supplies all three targets. The second ZIP supplies the fixed heads. Together they occupy 488.5 MB compressed. The [Genesis future-state guide](code/events_physion_depth/RUN_COMMANDS.md#genesis-future) covers the separate backbone download and inference.

| Selected ZIP | Why this run needs it |
|---|---|
| `raw-genesis-main-001.zip` | Original observations, ground truth and the three grouped partitions |
| `readouts-interventions-editors-001.zip` | Nine DINOv3 future heads used in both future prediction and intervention experiments |

## Install the files

```sh
python -m pip install huggingface_hub
python tools/prepare_experiment.py genesis-future --model dinov3_vitl16 --install
```

ZIPs go to `artifacts_download/` by default. Installation preserves the published directory structure under the repository root. If you already have the ZIPs, add `--archive-dir <folder>` to reuse them. The low-level installer also accepts individual files, for example `python tools/install_artifacts.py --archive-dir artifacts_download --archive raw-genesis-main-001.zip`. Supply a separate `--archive` for each selected file.

## Find the inputs for other tasks

The [experiment index](README.md#experiment-index) maps paper items to package selectors and execution guides. Each package may contain several models. The tool lists only the ZIP parts needed for the selected configuration. For example, LTX-2.5 IntPhys2 spans event parts 001 and 002, and Qwen3-VL IntPhys2 spans 002 and 003. Some multi-model packages contain names distinguished by case, including ViT-g and ViT-G. Install those on a case-sensitive filesystem. In WSL, keep the checkout in the Linux home directory.

| Where to look | What it tells you |
|---|---|
| [Model packages](MODEL_PACKAGES.csv) | Which ZIP parts contain a model's trained components for a task |
| [File manifest](RELEASE_MANIFEST.csv) | Exact paths of files inside each ZIP |
| [Archive sizes](ARCHIVES.csv) | Compressed and unpacked sizes |
| [Dataset viewer](https://huggingface.co/datasets/Agnoto/physics-probe-artifacts) | Purpose of each ZIP and when to download it |
| [Genesis data layout](GENESIS_DATA.md) | How to open RGB observations, masks, states and split metadata |
| [ABO data setup](ABO_DATA.md) | How to install the frozen experimental images, original masks and matching manifests |
| [Model sources](MODEL_SOURCES.csv) | Official pretrained weight source, revision, input specification and model environment |

Genesis has five raw-data packages. Select the main package for the nine original scenarios (1,332 clips). Viewpoint and new-shape controls each add 840 clips. Material controls use their own 1,440-clip package with an original-condition baseline. Native predictor interventions on decorrelated friction use the 128-clip decorrelated package. The selector includes `manifests-001.zip` for workflows that use the separate split, pairing or configuration records.

## ABO frozen experimental inputs

The following packages have been prepared and checked. Their Hugging Face upload is pending. Until the files appear in **Files and versions**, install local copies with `--archive-dir` using the [ABO input guide](ABO_DATA.md).

| ZIP | Size | Contents |
|---|---:|---|
| `raw-abo-mass-001.zip` | 16.464 MB | Original images and masks for all 2,145 mass manifest rows, including 96 rows with `valid=false`; the original valid subset has 2,049 samples |
| `raw-abo-material-001.zip` | 25.002 MB | Original images and masks for the final 3,183 material instances used by the unchanged 94,398-pair manifest |
| `manifests-001.zip` | 45.253 MB | Existing package with the original sample, split and pair manifests; install it when the relevant manifests are absent |

The two raw packages include their own sample indexes and source-attribution notices. Use the package for the selected task and retain the existing manifests and validity flags.

For PACO, IntPhys2, Something-Something v2, Physion++, RealImpact, RCT, Bonn and TUM RGB-D, prepare the media from the dataset's own source. Use the selected experiment guide for the required paths and sample IDs. Features, per-episode predictions and metrics are generated during the full runs. The two small CPU examples carry their own inputs. See [reproduction details](REPRODUCE.md) for task-specific preprocessing and components that require retraining.
