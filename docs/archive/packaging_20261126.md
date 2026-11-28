# Packaging notes

The delivered folder was copied before editing. Scientific values, data splits, model selections, prediction arrays, readout weights, editors, and archived replay results are preserved.

Windows extraction had merged case-only directory names and renamed some files with `(2)`. The intended paths were restored in the companion archives. In particular, `vjepa21_vitg` and `vjepa21_vitG` remain distinct model configurations; extract the full artifact tree on a case-sensitive Linux filesystem.

The public repository adds installation instructions, small CPU examples, tests, and links to experiment commands. Cleanup helpers validate their target paths before running; no experiment cleanup was performed during packaging.

The [paper results map](../../PAPER_RESULTS_MAP.md) retains reported values and documented differences. Dataset media and third-party backbone checkpoints remain external dependencies. Released readout and editor weights are supplied in the companion archives.
