# Deleted materials and how to rebuild them

The original runs produced large intermediate files (frozen features, caches, raw model outputs) that were deleted after the
results had been accepted, and some readout components were never written to disk. This file lists everything that a reader
might look for but will not find in this release, why it is missing, and how to rebuild it with the released code.
Dataset media (images, videos, audio, tactile recordings, depth maps) are never redistributed; only manifests, splits, pairings,
generation code and parameters are released (see [Data](docs/full_release.md#data)).

Paths are relative to the release root. `${DATA_ROOT}`, `${MODEL_ROOT}`, `${OUTPUT_ROOT}` and `${CODE_ROOT}` are the environment
variables described in [Environment variables](docs/full_release.md#environment-variables).

## 1. Intermediate features (deleted in every area)

No frozen features of any backbone are included, except two small sets noted below. Every paper number can still be recomputed
from the released per-sample predictions (level-1 replay, `replay/REPLAY_ERRORS.md`). To apply the released readouts to new
inputs, or to rebuild a readout, re-extract the features:

| Area | Deleted features (approximate size) | Rebuild entry point |
|---|---|---|
| Visual properties, layers, model size | ABO mass and ABO / PACO material features of all blocks and candidate keys; Genesis friction-set features; DINOv3 and V-JEPA 2.1 size families | `code/visual_properties_layers_scale/RUN_COMMANDS.md` (single-image extractor `probe_repo/scripts/v2_fair/00_extract.py`; all-block specs in `layerwise/`) |
| Full-PACO supplement | VideoMAEv2 ViT-g (20 GB), VideoPrism Large (11 GB), LTX-2.5 (277 GB), MiniMax-H3 (all layers, 4 noise levels) | `supplement_full_paco_20261112/code/RUN_COMMANDS.md` (`code/tasks/10_*extract*.sh`) |
| Genesis states and dynamics | per-layer pooled features of the first-round runs (10 models) and of the six-model re-extraction (about 40 GB) | `code/genesis_states_dynamics/RUN_COMMANDS.md` sections 1a and 2 |
| Audio and touch | RealImpact input clips and encoder features (15.5 GB); tactile features of all encoders and layers (10.6 GiB) | `code/audio_tactile/RUN_COMMANDS.md` sections A.3 and B.2 |
| Events, Physion++, depth | IntPhys per-time-step features (about 1.24 TB with caches); SSv2 features (about 260 GB); Physion++ features (60-80 GB); raw depth outputs (39 GB) | `code/events_physion_depth/RUN_COMMANDS.md` |
| Observation changes | pooled per-layer features of the six control models for every condition | `code/observation_controls/RUN_COMMANDS.md` sections 1-4 |
| Interventions and editors | pooled layer features on the Genesis main set; per-video context tokens of V-JEPA 2.1-L | `code/interventions_editors/RUN_COMMANDS.md`, `code/interventions_editors/native/RUN_COMMANDS_native.md` |

Kept and released: pooled features of every layer for the 1,012 IntPhys2 Main clips
(`predictions/events_physion_depth/intphys2_pca_features/`, the all-layer part in an optional sub-folder), the PCA16 coordinates
stored inside every pooled LEACE editor (`editors/pooled_leace/*/*/leace.npz`, key `z_pca16`), and the pooled baseline features
of the native V-JEPA 2.1-L heads (`readouts/interventions_editors/native_vjepa21/baseline_pooled_features/`).

**Expected agreement after re-extraction.** With the released extraction code on an H100 GPU (bf16 autocast as in the original
runs), the released ridge / LDA heads reproduce the released per-sample predictions to about 1e-14 (level-3 replays of DINOv3
ViT-L/16 on ABO mass, V-JEPA 2 ViT-L on Physion++, DINOv3 ViT-L/16 on Genesis). On CPU, or with a different GPU numeric path,
differences of about 1e-2 in log2 mass and a few 1e-2 in class scores were observed without changing predicted classes. Model
weights must match the model configurations and revisions in `MODEL_SOURCES.csv`.

## 2. Readouts not saved in the original runs

| Missing readout component | Paper items affected | Rebuild | Expected error |
|---|---|---|---|
| Single-image ridge (mass) and LDA (material) heads of SigLIP 2 Base, MAE ViT-L/16, FLUX.1-schnell and DINOv3 ViT-S/B/H+/7B (candidate-layer protocol) | Table 2, Table 10, Figures 4 and 11 | Re-extract features (section 1), then re-run `e_r_run_readout.py` with `V2F_SAVE_HEADS=<dir>` (code under `code/visual_properties_layers_scale/probe_repo/`). Ridge (alpha chosen on validation, ties to the larger alpha) and PCA-whitened LDA are closed form. Final-block DINOv3 S/B/H+/7B mass ridge heads from a later bit-identical re-extraction are released under `readouts/visual_properties_layers_scale/model_size/`. | Deterministic given the features; for the models whose heads were saved, the same procedure reproduced the saved predictions to 1e-13. Compare the rebuilt predictions with the released per-sample prediction files. |
| MiniMax-H3 single-image mass ridge head | Table 2 (MiniMax-H3 mass) | Same procedure as above with the MiniMax-H3 extractor (`supplement_full_paco_20261112/code/tasks/10_minimax_h3_extract_w*.sh` for the features). | As above. |
| Input standardisation of every material MLP readout (L2 normalisation followed by a standard scaler fitted on the training instances of each split): layer-wise run, V-JEPA 2.1 and DINOv3 size families, and the full-PACO supplement (VideoMAEv2, VideoPrism, LTX-2.5, MiniMax-H3) | Table 20, Figures 2, 4, 11 (material MLP); full-PACO MLP results | The MLP weights are released, but they cannot be applied to new features without the scaler. Re-extract the training-instance features of the split (instance lists in the PACO manifests), L2-normalise, fit `StandardScaler` in float64, then apply the released weights (`preprocess` in `material_mlp/m2_mlp.py`; `mlib.py`). Mass MLP heads include their scaler. | Deterministic given the features. Feature differences of about 1e-7 (observed for VideoPrism re-extraction) changed MLP scores by up to 1e-3. Re-training an MLP whose selected configuration uses dropout changes scores by about 0.003-0.008 (dropout masks were not seeded). |
| PACO LDA heads of non-selected blocks in the layer-wise run | Table 20 final-block LDA of Qwen3-VL, VGGT and Cosmos; Figure 3 material curves | Only the validation-selected block was saved; the per-block test metrics are released (`paco_material_lda_metrics_R3_allkeys.csv`). Refit with the layer-wise specs on re-extracted features. | Closed form; expected to match the released per-block metrics to display precision. |
| Fixed-future-readout heads of non-selected layers; audio readouts of non-selected layers / pools; observation-control heads of non-selected layers; IntPhys readout checkpoints and heads of non-paper diagnostics | none (selection candidates) | Selection logs are released next to each readout (`selection_validation_grid.json`, `selection_logs/`, `selection_log.json`); rerun the readout scripts. | - |

## 3. Per-sample predictions not saved

| Missing predictions | Paper items | What is released instead | Rebuild |
|---|---|---|---|
| Per-pair LDA predictions of non-selected PACO blocks (layer-wise run, and LTX-2.5 final block in the full-PACO run) | Table 20 (some final-block LDA cells), Figure 3 material curves | per-block metric tables | apply refitted heads (section 2) to re-extracted features |
| Per-video Genesis ridge predictions of non-selected layers | Table 20 and Figure 2 (mean speed, friction, final block), Figure 3 Genesis curves | per-layer metric files and the ridge heads of every Genesis layer | apply the released heads to re-extracted features |
| Ridge per-sample predictions of the Original / Refit regression cells at the common layer (observation changes) | none (the paper reports the MLP readouts) | ridge heads `readouts/observation_controls/genesis_regression/{fixed,refit/<cond>}/<model>/<target>/ridge_seed<seed>.npz` | `apply_head.py` on re-extracted features |
| Per-sample exchange predictions of the pooled intervention run | Table 21 exchange columns | recomputed from the released editors: `predictions/interventions_editors/pooled/main/*/*/exchange_predictions_recomputed.npz` (identical aggregates) | - |
| Full-precision per-clip class probabilities (audio classification) | Tables 13, 17 | probabilities in float16 (original design); full-precision per-run metrics in the selection logs | near-tied argmax decisions can change accuracy by at most 0.0011 |

## 4. Details by area


### 4.1 Visual object properties, readout type, layers and model size (Tables 2, 10, 20; Figures 2, 3, 4, 11)

| Missing material | Why | How to rebuild |
|---|---|---|
| Intermediate features of every run (ABO mass and ABO / PACO material features of all blocks and candidate keys; Genesis friction-set features of all blocks; DINOv3 / V-JEPA 2.1 size families) | deleted after the runs to free disk space | Re-extract with `code/visual_properties_layers_scale/probe_repo/scripts/v2_fair/00_extract.py` (single-image protocol; the layer-wise runs use the all-block model specs in `layerwise/image_properties/` (all-block model specs)) and the Genesis code in `layerwise/genesis_friction/` (commands in `RUN_COMMANDS.md`). Inputs: ABO / PACO images and masks under `${DATA_ROOT}`, model weights under `${MODEL_ROOT}`. |
| Single-image ridge / LDA heads of SigLIP 2 Base, MAE ViT-L/16, FLUX.1-schnell, DINOv3 ViT-S/B/H+/7B (candidate-layer protocol) and the MiniMax-H3 mass ridge | the original runs did not save heads | Re-run `e_r_run_readout.py` with `V2F_SAVE_HEADS=<dir>` on re-extracted features. Ridge (alpha chosen on validation, ties to the larger alpha) and PCA-whitened LDA are closed-form and deterministic; for other models the same procedure reproduced the saved predictions to 1e-13. Final-block DINOv3 S/B/H+/7B mass ridge heads from a later re-extraction (bit-identical results) are released under `readouts/visual_properties_layers_scale/model_size/`. |
| PACO LDA heads of non-selected blocks in the layer-wise run (needed only for Table 20 final-block LDA of Qwen3-VL, VGGT and Cosmos, and for the Figure 3 material curves) | only the validation-selected block was saved | Same as above with the layer-wise specs; the per-block test metrics are released (`paco_material_lda_metrics_R3_allkeys.csv`). |
| Per-pair LDA predictions of non-selected blocks; per-video Genesis ridge predictions of non-selected layers | the runs wrote predictions only for the selected block / layer; metrics of every block / layer were kept | Apply the released heads (all Genesis layers are released) to re-extracted features; the released per-layer metrics give the expected values. |
| Input preprocessing of the material MLP heads (L2 normalisation + StandardScaler fitted on the training instances of each split) for the layer-wise run, the V-JEPA 2.1 size family and the DINOv3 size family | not saved by the original MLP code | Deterministic: L2-normalise the training-instance features of the split (instance lists in the PACO manifests), fit `StandardScaler` (fp64), then apply the released weights (`material_mlp` code: `mlib.py` / `m2_mlp.py`). Mass MLP heads include their scaler. |
| Mass MLP heads of the 49 leave-one-category-out folds (`mass_mlp_full`, about 13 GB) and material MLP score caches (`fits/`) | not used by any paper number | Kept in the original run folders, not released; re-run `mass_mlp_lw.py` / `m2_mlp.py` if needed. |
| Original plotting scripts of Figures 2, 3, 4 and 11 | not found on disk | Reconstructed plotting script and plotting data: `code/visual_properties_layers_scale/figures/`. |
| MLP dropout randomness | dropout masks were not seeded | Re-running an MLP readout whose selected configuration uses dropout 0.3 changes the score by about 0.003-0.008; ridge and LDA are exact. |


### 4.2 Full-PACO supplementary run (supplement_full_paco_20261112/)

Paths in this subsection are relative to `supplement_full_paco_20261112/`.

| Deleted / not included material | Size | When / why | How to rebuild |
|---|---|---|---|
| Frozen features of VideoMAEv2 ViT-g (all 40 blocks, original-rule and fallback pooling, 41,249 PACO instances) | 20 GB | deleted by the run after its automatic acceptance passed | `code/tasks/10_videomaev2_g_extract.sh` (= `code/videoenc/run_extract.sh videomaev2_g $OUTPUT_ROOT/features/videomaev2_g`, env `vjepa_probe`, 1 GPU, about 1 GPU-hour) |
| Frozen features of VideoPrism Large (all 28 blocks) | 11 GB | same | `code/tasks/10_videoprism_l_extract.sh` (env `videoprism_jax`, 1 GPU, about 1 GPU-hour; the re-extracted last block can differ from the stored predictions by ~1e-7, which changes MLP scores by up to 1e-3, see acceptance record 01) |
| Frozen features of LTX-2.5 (48 blocks x 4 noise levels for PACO, x 5 for ABO mass) | 277 GB, 1,728 files | deleted after `ALL_OK` | `code/tasks/10_ltx25_ext_all_paco_p{0..7}of8.sh`, `10_ltx25_ext_all_mass.sh` (env `ltx25_probe`, about 3 GPU-hours, 36 GB GPU memory, ~43 GB host memory per process) |
| Frozen features of MiniMax-H3 (50 layers x 4 noise levels) | not recorded | deleted after the automatic acceptance | `code/tasks/10_minimax_h3_extract_w{0..3}.sh`, `11_minimax_h3_extract_lw_w{0..3}.sh`, `20_minimax_h3_merge_check.sh` (env `v2f_diffusion`, about 2.8 GPU-hours, ~69 GB GPU memory) |
| Material MLP input standardisation (mean/scale over the training instances of each split) | - | never stored by the run (recomputed from features at training time) | deterministic: re-extract the features above and call `preprocess` in `code/*/material_mlp/m2_mlp.py` (L2 normalisation, then standardisation fitted on the training instances of the split) |
| Per-candidate MLP score dumps (`fits/*.npz`: validation and test scores of all 8 hyper-parameter combinations x 3 seeds per unit) | 4.4 GB | omitted from the release (selection is logged in each unit's `hyperparams.csv`) | re-run the MLP tasks (`31_*_mlp_c*`, `24_ltx25_mlp_lw_paco_full_g*`, `45_minimax_h3_mlp_g*`) on re-extracted features |
| Old-subset reproduction read-outs (fallback off, previous instance lists) and their predictions | 1.4 GB (weights) | omitted (acceptance evidence only, not used in the paper); results summarised in `acceptance/` | `20_*_repro.sh`, `20_ltx25_ro_v2f_paco_repro.sh`, `21/22_ltx25_*_repro.sh`, `30_minimax_h3_readout_old_subset.sh` |
| Second copies of video-encoder MLP weights (`heads/material_mlp`) | 5.2 GB | byte-identical duplicates, not stored twice | `readouts/DEDUPLICATED_FILES.csv` |
| Smoke-test features and self-test fake features | 53 MB + 55 MB | deleted at the end of the run | `code/videoenc/smoke.sh`, `code/ltx/smoke_extract.sh`; self-tests used random features |
| Per-task logs, queue ledger, run-time Chinese summaries | < 5 MB | not released (contain host names and internal notes); the complete commands are in `code/tasks/` and `code/RUN_COMMANDS.md` | - |


### 4.3 Genesis physical states and dynamical parameters (Tables 3, 8, 14, 15)

| material | status | rebuild |
|---|---|---|
| Genesis videos (`raw.mp4`, `video.npz` with RGB + target masks) of the 1,332 main-set trajectories | exist in the original data package but are not redistributed (media) | `code/genesis_states_dynamics/data_generation/` (plan -> generate -> visibility repair -> labels; held-out directions via `physics_direction_freshholdout_20260918`). All generating parameters, partitions and simulator state trajectories are in `manifests/genesis_states_dynamics/`; video hashes in `genesis_main_generation_records.csv` allow checking a regenerated video. Bit-exact rendering is not guaranteed across Genesis/driver versions (the version used originally is not recorded). |
| Intermediate per-layer pooled features of the first-round runs (all 10 models of Tables 3/14) | deleted after the runs | re-extract with the commands in `code/genesis_states_dynamics/RUN_COMMANDS.md` section 1a (model weights per `MODEL_SOURCES.*`). The released heads then reproduce the released predictions (level-3 replay). |
| Intermediate features of the six-model re-extraction (Table 15), about 40 GB | deleted after the runs (deletion manifest of the run directory) | `RUN_COMMANDS.md` section 2. |
| Readout heads, per-sample predictions, selection logs | kept and released for every printed cell | - |
| Plotting scripts | not applicable (no figure in this area) | - |
| Original locked manifest JSON of the data package | not released verbatim (contains absolute paths of the generation machine) | released as `genesis_main_manifest.csv` with the same rows/order (two path columns dropped); `code/genesis_states_dynamics/release_tools/export_manifest.py` documents the conversion. |


### 4.4 Audio (RealImpact) and touch (RCT) (Tables 4, 7, 11, 12, 13, 17)

| Material | Status | Size when deleted | Rebuild |
|---|---|---|---|
| RealImpact encoder input clips `clips_{raw,norm}.npy` (20,400 x 32,000) | deleted after the runs | part of 15.5 GB (with features) | `ri_export_clips.py` from the RealImpact first-hit recordings and `manifests/audio_tactile/realimpact/manifest_realimpact_full.csv`; global gain in `clips_meta.json` |
| Audio features `emb_<encoder>_{raw,norm}.npy` (BEATs, random BEATs, log-mel, AudioMAE, AST, Whisper-large-v3, Qwen2.5-Omni audio) | deleted after head / prediction export and replay checks | 15.5 GB total (16 files incl. clips) | `ri_extract*.py` (RUN_COMMANDS.md section A.3), GPU, deterministic up to GPU numerics |
| Per-pair scores of non-selected material-pair configurations | deleted after packing | 3.9 GB | rerun `ri_material_probe.py` with `--save_scores` |
| Tactile features (all encoders, layers, inputs, pixel baseline, audit variants) | deleted after the runs (127 files) | 10.6 GiB | `engine/extract.py` and `scripts/7*_extract_*.py` (RUN_COMMANDS.md section B.2) |
| Readouts of non-selected candidate layers / pools (audio) | not shipped (selection logs only) | - | rerun the probe scripts; logs in `readouts/audio_tactile/audio/selection_logs/` |
| Frame-level tactile pair scores (`sims_*_frame`, `pred_frame`) and the pairwise-loss projection | kept in the original work tree, not shipped (not used by any paper table) | ~25 MB per configuration | `engine/evaluate.py --method P1pair` / frame level is produced by the same call |

Consequences: level-2 replay (re-predicting from stored features) is impossible; level-3 replay re-extracts features for a
few samples (`replay/audio_tactile/replay_level3_cpu.py`; BEATs, log-mel, RMS, pixel baseline and SPARSH-MAE were checked on CPU).
Per-clip class probabilities of the audio classification tasks were saved as float16 (original design), so a few near-tied
argmax decisions cannot be reproduced exactly from the released files (max effect 0.0011 accuracy); full-precision per-run
metrics are released in the selection logs.


### 4.5 Physical events, Physion++, future states and native depth (Tables 5, 9, 16, 18, 23; Figures 7-10)

#### IntPhys2 (Table 5 IntPhys2 columns, Table 18, Figures 7-10)
- Per-time-step encoder features of the 1,432 IntPhys clips (`features/intphys2/<row>/main/*.npz`, about 1.24 TB including the
  resident readout caches and the lazy-store cache) were deleted after the readouts. Rebuild: run the extractors in
  `code/events_physion_depth/intphys/` (RUN_COMMANDS.md section 1a; GPU, the IntPhys frame caches under `$DATA_ROOT/intphys_frames`
  are rebuilt from the IntPhys2 / IntPhys 2019 videos with `code/events_physion_depth/intphys/lib/mass_probe/intphys/frames.py`).
- Still available and released: pooled features of every layer for the 1,012 IntPhys2 Main clips
  (`predictions/events_physion_depth/intphys2_pca_features/optional_all_layers/`, time-mean and mean |delta|), enough to rebuild the
  PCA figures but not the temporal readouts (which need the per-time-step grid features).
- Readout checkpoints (`checkpoints/`, inner-fold selection state, 0.1-0.5 GB per row) and readout heads of non-paper heads/controls
  (R2-topk, R2b, C1-C9 / leave-one-category-out / C5 controls, IntPhys 2019 dev, fixed-sigma and no-PCA diagnostics; about 9 GB) are not released;
  their selection records are in `readouts/events_physion_depth/intphys/<row>/selection_log.json`. Rebuild by rerunning
  `run_readout_v3.py` (all heads and controls are produced by default).
- Level-2 replay of the IntPhys2 readouts is therefore impossible; level 3 (re-extract 8-16 clips on GPU and apply the released
  heads) was not run.

#### SSv2 collisions (Table 5 Coll. column)
- Encoder features (`features/ssv2/<row>/*.npz`, about 260 GB for all rows, plus the readout slice cache) were deleted.
  Rebuild: RUN_COMMANDS.md section 2 (needs the SSv2 videos and the 32/33-frame caches produced by `ssv2/data_prep/verify_and_frames.py`).
- The video files and frame caches are not redistributed (dataset licence); ids and splits are in `manifests/events_physion_depth/ssv2/`.

#### Genesis future states (Table 5 Disp./Ang./Rot.)
- Genesis features were deleted (about 40 GB); the fixed future readouts and their predictions are released by the intervention area
  (`readouts/interventions_editors/fixed_future_heads/`). Rebuild of features: see the Genesis code (`code/genesis_states_dynamics`).

#### Plotting scripts
- The original plotting script of Figures 7-10 was not found. `code/events_physion_depth/figures/plot_intphys2_pca.py` is a
  reconstructed script that redraws the figures from the released plotting data (styling approximate).


#### Physion++ (Tables 9 and 16)
- Encoder features (`features_venc/physionpp/<ckpt>/{readout,test}/<uid>.npz`, about 60-80 GB for 15 encoders, plus
  `timemean_cache.npz`): deleted after the readouts. Rebuild: `code/events_physion_depth/physion/extract_physionpp.py --ckpt <ckpt>`
  (1 GPU, 0.2-1 h per encoder) from the 32-frame cache produced by `scripts/prep_frames.py`.
- Frame and mask caches (`frames32/`, `masks32/`, about 27 GB) and the extracted per-trial metadata npz: derived from the
  public dataset media, not released. Rebuild with `scripts/download_physionpp.sh`, `extract_meta.py`, `prep_frames.py`,
  `build_trials.py` (the released `trials.parquet` lets the rebuilt table be checked row by row).
- Readouts/predictions of the 10 encoders not shown in the paper (other V-JEPA 2/2.1 sizes, VideoMAEv2-B, VideoPrism-B,
  Qwen3-VL-2B/4B): exist in the original run directory but are not released (not part of a paper result).
- The original table-building script rendered internal tables; only its control computation is released
  (`physion_controls.py`, verbatim).

#### Native depth (Table 23)
- Raw float16 disparity outputs (`raw/<setting>.npy`, about 39 GB for 14 sequences x 9 settings) and the GT validity masks
  (`mask.npz`): not released (size; the masks are derived from the dataset depth maps). Rebuild with `vn_infer.py` and
  `vn_eval.py` (about 6 GPU hours in total); the released `raw_meta/*.json` contain the shuffle permutations and audit
  statistics for checking a rebuild.
- Case-study figures and the internal Markdown report of the aggregation script: not part of the paper; not released.


### 4.6 Observation changes, Fixed / Refit (Figure 5, Table 19)

| material | status | rebuild |
|---|---|---|
| Pooled per-layer features of all six control models for every condition (main set 420 videos x 7 inputs, new shapes 840, material 1440 x 9 conditions) | deleted after the runs to free disk space (deletion logs of the three run folders) | re-extract with the commands in code/observation_controls/RUN_COMMANDS.md (sections 1-4, "features"); needs the videos of the Genesis packages and one H100 per extraction task |
| Videos of the three supplementary packages (new shapes, new cameras, synthetic materials) and of the Genesis main set | not released (media) | regenerate with the package generation code (RUN_COMMANDS.md) using the released plans/manifests |
| Ridge per-sample predictions of the Original / Refit regression cells at the common layer | never saved (runs stored per-layer ridge heads and per-split selected-layer predictions only); not used in the paper (paper reports MLP) | apply `readouts/observation_controls/genesis_regression/{fixed,refit/<cond>}/<model>/<target>/ridge_seed<seed>.npz` (`apply_head.py`) to re-extracted features |
| Heads of non-selected layers | not released (layer-search candidates) | per-layer scores in `readouts/observation_controls/selection_logs/`; retrain with the readout scripts |
| Material texture images | not released (generated inputs) | `genesis_material_pack/03_code_and_protocol/code/textures.py` |
| Superseded versions (2026-11-05 temporal / reverse / camera controls with ridge only, per-split layers and the old window; 2026-11-07 shape controls with candidate layers) | not released | replaced by the protocol used in the paper (all layers, common validation-selected layer, frames 0-31 / 0-32, MLP and ridge) |
| ABO turntable material control (start azimuth +180 deg as viewpoint substitute) | not released | not part of the final paper |

Level-3 replay was run for the material readouts (DINOv3-L, 12 re-extracted videos on CPU, released extractor + released heads):
predicted classes identical in 120/120 cases (R/replay/observation_controls/replay_level3_material.json). A regression-target level-3
check (e.g. mass, mean speed) needs the main-set videos of the Genesis base package and was not run; the same script pattern applies
(temporal_controls/extract/perframe.episode -> mean over the condition frames -> readouts/.../apply_head.py).


### 4.7 Interventions and editors (Figure 6, Tables 21, 22)

#### Pooled-representation interventions (Table 21, Figure 6(a)(b))

| material | status | how to rebuild |
|---|---|---|
| Pooled layer features of the six models on the Genesis main set (all layers; `features/genesis/...`) | deleted after acceptance | Re-extract with the Genesis feature extractors (`code/genesis_states_dynamics/`, GPU), then `run_readout.py --stage e0` (+ `sigstar` for LTX-2.5 / Cosmos). Not needed to reproduce Table 21: every editor stores the PCA16 coordinates of all rows (`editors/pooled_leace/*/*/leace.npz`, key `z_pca16`), and `replay/interventions_editors/replay_pooled_level2.py` re-runs the experiments from them bit for bit. |
| Raw-feature-space random control (`random_raw`) results | computed in the original run on re-extracted features; not printed in the paper; per-seed results not released | `run_random_controls_raw_space.py --model <m> --win old` after re-extraction (configuration in `editors/pooled_protocol.json`). |
| Per-sample exchange predictions of the original run | never stored (only aggregate donor MAE / oracle MAE / direction accuracy) | recomputed from the released editors: `predictions/interventions_editors/pooled/main/*/*/exchange_predictions_recomputed.npz` (identical aggregates). |
| Readouts refitted on edited dev features (`edited_refit_r2`) | heads not stored; values kept in the per-seed summaries; not printed | refit `LinearHead` on `er.erase(z[dev], alpha)` (see `graded_edits.py`). |
| Non-selected layer heads of the fixed future readouts | never stored (only validation grids) | `selection_validation_grid.json` lists every (layer, alpha) candidate. |
| VideoMAEv2-g and the decorrelated-supplement runs of the pooled edits | computed in the original run, not printed in the paper; not released | `graded_edits.py --model videomaev2_g`; `GENESIS_DATASET=decorrelated python graded_edits.py --model <m>`. |
| Original plotting script of Figure 6(a)(b) | not found | reconstructed plotting script `code/interventions_editors/figures/plot_figure6ab.py` (+ `make_figure6ab_data.py`). |
| Genesis videos (main set and decorrelated supplement) | not released (media) | regenerate with the Genesis generation code; the decorrelated supplement: `code/interventions_editors/decorrelated_supplement/` + `manifests/interventions_editors/decorrelated_supplement/plan_decorrelated.json`. |

#### Deleted / not released materials: native V-JEPA 2.1-L predictor interventions

| material | status | how to rebuild |
|---|---|---|
| Per-video context-token features of V-JEPA 2.1-L (9216 x 1024 fp32 per video, plus token object coverage and pooled baseline predictor features), main friction/rotation and decorrelated friction | deleted after acceptance (part of a 39.6 GB feature directory of the original run) | `code/interventions_editors/native/extract.py --scene {friction,rotation,friction_p14 (= decorrelated friction)}` on GPU with the official V-JEPA 2.1-L checkpoint (MODEL_SOURCES row vjepa21_vitl) and the Genesis videos (not released; regenerate with the Genesis generation code and parameters). Pooled baseline features needed by the heads are released (`readouts/interventions_editors/native_vjepa21/baseline_pooled_features/`). |
| Edited context tokens / predicted future tokens per condition | never stored (only pooled predicted tokens for baseline and the 8 deletion/exchange strengths, released inside `preds.npz`) | re-run `edit.py` (step 3 of RUN_COMMANDS_native.md) after re-extraction |
| Erasers of the candidate apply rules (objonly, covw, clscenter) and of the earlier single-map / unweighted versions | kept in the original run, intentionally not released (not used for paper numbers) | `save_erasers.py` refits all schemes deterministically; selection log released (`editors/native_vjepa21/selection/apply_rule_selection.json`) |
| Per-sample predictions of candidate runs and earlier versions (appendix diagnostics) | kept in the original run, not released | `edit.py --apply <rule> --out-root cand_<rule>` / `--weights all` |
| Per-dose control runs (per-sample) | kept in the original run; only their summary tables are released (`summary_tables/dose_controls*.csv`) | step 4 of RUN_COMMANDS_native.md |
| Original paper plotting script for Figure 6(c) | not found | reconstructed plotting script `code/interventions_editors/figures/plot_figure6c.py` |
| Anchor re-run of the earlier native-predictor friction/relations experiments | kept in the original run, not released (not in the paper) | - |
