# Experimental artifacts

The [CPU examples](README.md#quick-start) include their input records. For the full experiments, install the companion artifact ZIPs into the repository tree.

## Contents

| Content | Installed path |
|---|---|
| Trained readouts and configuration-selection records | `readouts/` |
| Intervention editors and retained reduced coordinates | `editors/` |
| Predictions, metrics, and retained features | `predictions/` |
| Samples, splits, pairings, and generation settings | `manifests/` |
| Full-PACO supplementary artifacts | `supplement_full_paco_20261112/` |

The archives contain experiment outputs and metadata. Obtain raw dataset media and third-party backbone checkpoints separately, following [model sources](MODEL_SOURCES.md) and each area's `RUN_COMMANDS.md`.

Public download hosting is being prepared. These instructions use the companion ZIPs distributed with the repository.

## Installation

Use a **case-sensitive Linux filesystem**: `vjepa21_vitg` and `vjepa21_vitG` identify different architectures and must remain separate paths.

Place the companion ZIPs in a download directory, then run from the repository root:

```bash
python tools/install_artifacts.py --archive-dir /path/to/downloads --root .
```

Archive members already use repository-relative paths. The installer places them into the corresponding directories. Preserve the full-PACO folder name and the model/readout hierarchy.

To install one archive:

```bash
python tools/install_artifacts.py --archive-dir /path/to/downloads --root . \
  --archive editors-native-vjepa21-001.zip
```

Archive names and contents are listed in `ARCHIVES.csv` and `RELEASE_MANIFEST.csv`.

## Run an experiment

For complete setup, follow the [full experiment guide](docs/full_release.md). Each area's `RUN_COMMANDS.md` identifies the appropriate environment, input paths, and commands.

Some archived replay scripts write their comparison reports in place. Run those scripts in a working copy if you want to preserve the supplied reports. The two bundled examples accept separate output directories.

Several original readout heads and material-MLP preprocessing parameters were never saved. [Rebuild guidance](DELETED_MATERIALS_AND_REBUILD.md) lists the affected tasks and the features needed to rebuild them. See [license status](LICENSE_STATUS.md) for project and third-party terms.
