# Companion artifact compatibility

This revision adds bilingual documentation and keeps the bundled CPU examples available before installing the full artifact collection.

Use the `ARCHIVES.csv` and `RELEASE_MANIFEST.csv` supplied with this code revision when running `tools/install_artifacts.py`. They describe the archive names, installation paths, and file sizes.

The full artifact tree requires a case-sensitive Linux filesystem to retain `vjepa21_vitg` and `vjepa21_vitG` as distinct configurations. The bundled CPU examples run independently of that tree.

See [artifact installation](../ARTIFACTS.md) for the installation command and [the repository README](../README.md) for the examples.
