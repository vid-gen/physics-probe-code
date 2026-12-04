# Supplement: full-PACO material re-run for four video models (and LTX-2.5 ABO mass)

This folder is a self-contained sub-package of the paper's release. It contains everything of one supplementary run:
code, sample/split/pair manifests, all trained read-outs, per-sample predictions, acceptance records and a replay.

## What the run did
PACO material readout pools the feature cells that an instance mask covers by at least 50%. On coarse feature grids some instances
have no such cell; the original pipeline dropped them, so four video models had been evaluated on fewer PACO instances than the
image models. This run re-evaluated **VideoMAEv2 ViT-g, VideoPrism Large, LTX-2.5 (video branch) and MiniMax-H3** on exactly the
instance and pair sets used for DINOv3 ViT-L/16 and MAE ViT-L/16 (40,561 of 41,249 PACO instances; 13,893 seen-material,
11,658 held-out-material and 9,686 same-category test pairs). The only change to the original pipeline is a **pooling fallback**:
an instance without any >= 50%-covered cell pools its highest-coverage cell (ties averaged). Fallback instances among the used set:
17 (VideoMAEv2), 21 (VideoPrism), 9,287 (LTX-2.5), 9,287 (MiniMax-H3). Everything else - inputs, layers, noise levels, read-out types,
hyper-parameter grids, seeds, layer selection, metrics - is unchanged, and an old-subset reproduction with the fallback switched off
reproduced all previous numbers before the full run (`acceptance/`). LTX-2.5 ABO mass (same 2,049 images and splits as DINOv3/MAE)
was re-run as well and reproduced the previous values exactly.

## Relation to the main package and to the paper
The main package refers to this folder instead of duplicating it. Paper cells produced by this run (full list with paths in the main
package's results map, rows `paco_material_abo_mass/...`):
* Table 2 (visual mass and material read-outs): the material Seen / held-out / Retained cells of VideoPrism Large, VideoMAEv2 ViT-g,
  MiniMax-H3 and LTX-2.5 (unified evaluation, LDA), and the LTX-2.5 mass cells (ridge; identical in the previous run).
* Table 20 (final-block linear vs MLP read-outs): the LTX-2.5 row (mass ridge 1.577, mass MLP 1.110, material LDA 0.533, material MLP 0.622).
* In the released figures, Figure 2(a) uses the final-block ABO mass results for LTX-2.5.
  Figure 2(b) uses final-block PACO material LDA and MLP scores of 0.5332 and 0.6223.
  Figure 3(b) uses the 48 per-block LDA scores on the same 13,893 seen-material test pairs.
  The plotting inputs are [Figure 2](../code/visual_properties_layers_scale/figures/figure2_data.csv)
  and [Figure 3](../code/visual_properties_layers_scale/figures/figure3_data.csv).
* Section 4 reports the seen-material accuracy range. Appendix C describes the common PACO instance and pair sets.
* The LTX-2.5 layer-wise results with validation layer selection (`*/ltx25/paco_layerwise*`, `abo_mass_layerwise`) are a supplement;
  Table 2 uses the unified evaluation for LTX-2.5.

## Layout
| Folder | Content |
|---|---|
| `code/` | the code that produced the results: `shared/` (the frozen probing library `src/mass_probe`, extraction and read-out entry points `scripts/v2_fair/00_extract.py`, `scripts/v2_fair/e_r_run_readout.py`, model cores for LTX-2.5 and MiniMax-H3, video-encoder adapters `v2f_models/`, `venc_code/`), per-model wrappers `videoenc/`, `ltx/`, `minimax_h3/`, the task queue `queue/`, the 101 executed task scripts `tasks/`, `env.sh`, and `RUN_COMMANDS.md` (environments, complete commands, read-out settings) |
| `manifests/` | instance manifest, shared exclusion set, canonical index, DINOv3/MAE reference lists, per-model instance and pair lists, fallback records (which instances and which cells), coverage tables, ABO mass samples and splits - see `manifests/README.md` |
| `readouts/` | all read-outs used for reported numbers: linear heads (thresholds, logistic weights and scaler, PCA, LDA), ridge heads (scaler, coefficients, alpha per fold), material MLP weights (`weights/`, all layers x 6 splits x 3 seeds), mass MLP heads, and selection logs - see `readouts/README.md` |
| `predictions/` | per-sample predictions (sample ids, ground truth, scores, decisions, split, test kind, read-out, layer) and recorded metrics - see `predictions/README.md` |
| `summaries/` | per-model summaries and supplementary ranking tables (csv/json) |
| `acceptance/` | English records of the four independent acceptance reviews, conventions, and the machine-readable checks |
| `replay/` | small-sample replay scripts and `replay_errors.csv` |

## How to run
```bash
export DATA_ROOT=... MODEL_ROOT=... OUTPUT_ROOT=...   # data, Hugging Face cache, run directory (see code/env.sh)
source code/env.sh
# full pipeline: code/RUN_COMMANDS.md (queue of code/tasks/*.sh, or the same tasks by hand)
python replay/replay_level1.py                      # CPU check of every reported number from the released predictions
```

## Deduplication
The original run stored every video-encoder MLP weight twice (once in the unit folder, once under `heads/material_mlp`). The release keeps
one copy; the 2,040 byte-identical second copies (about 5.2 GB) are listed in `readouts/DEDUPLICATED_FILES.csv`.
`readouts/HEADS_AND_WEIGHTS_INVENTORY.csv` accounts for every file of the run's `heads/` and `weights/` folders.

## Known limitations
* Intermediate features (more than 300 GB) were deleted after acceptance; see the main package's deleted-materials list for rebuild commands.
  Consequently the material MLP input standardisation (mean/scale over training instances, not stored by the run) must be recomputed from
  re-extracted features before the released MLP weights can score new features.
* Old-subset reproduction read-outs (1.4 GB) and the per-candidate MLP score dumps (4.4 GB) are not included (their role is covered by
  the acceptance records and by `hyperparams.csv` selection logs).
* Path anonymisation: records use `<DATA_ROOT>`, `<MODEL_ROOT>`, `<OUTPUT_ROOT>`; manifests use the prefix `/legacy_project_root`, which the
  code maps to `${DATA_ROOT}`. The canonical index retains the instance order. Free-text notes in a few
  json files were translated. Two summary scripts (`code/videoenc/ranking.py`, `code/minimax_h3/bin/methods_summary.py`) keep a few
  Chinese column names because they read a table of the main image-encoder results that uses those names.
* Video-encoder checkpoints are read from `${DATA_ROOT}/cache/venc_weights/`; model revisions are listed in the main package's
  model-source table.
