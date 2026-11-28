# Run commands: interventions and editors (Table 21, Table 22, Figure 6)

All commands were run in the conda environment **`diffusion_encoder`** (Python 3.10, numpy, scipy, scikit-learn, torch 2.6;
see `env/` at the release root). Feature extraction for the Genesis main set is described by the Genesis area
(`code/genesis_states_dynamics/`); the extracted layer features were deleted after acceptance (see
`DELETED_MATERIALS_AND_REBUILD.md`), so steps 1-2 need re-extracted features, while steps 3-6 can be rerun from the
released editors (see `replay/interventions_editors/`).

Environment variables (all paths are parameterised):

| variable | meaning |
|---|---|
| `OUTPUT_ROOT` | run root; mirrors the original layout `OUTPUT_ROOT/paper_runs_20261105/{features/genesis, results/...}` and `OUTPUT_ROOT/paper_runs_20261108_night/...` |
| `DATA_ROOT` | data root; `DATA_ROOT/genesis_main/` = Genesis main controlled package (episodes/<task>/<episode_id>/{video.npz,states.npz}); `DATA_ROOT/genesis_decorrelated/` = decorrelated supplement |
| `GENESIS_MANIFEST` | locked 1332-row Genesis main manifest (default `DATA_ROOT/genesis_main/manifest_locked.json`; released by the Genesis area under `manifests/genesis_states_dynamics/`) |
| `GENESIS_LABELS_CSV` | label file (default `manifests/interventions_editors/labels_genesis_v1.csv`) |
| `GENESIS_DATASET` | `main` (default) or `decorrelated` (decorrelated supplement; not printed in the paper for pooled edits) |
| `MODEL_ROOT` | model weights (only for the native-predictor part, see `native/RUN_COMMANDS_native.md`) |

Seeds: grouped split seeds 91801, 91802, 91803 (train/val/test partitions of base-condition groups, fixed in the manifest).
Random-number seeds of the controls are derived from the split seed (see `editors/pooled_protocol.json` and each
`editors/pooled_leace/<model>/<cell>/edit_config.json`).

Model short names: `dinov3_vitl16` (DINOv3 ViT-L/16), `vjepa21_vitl` (V-JEPA 2.1 ViT-L), `qwen3vl_8b_vis` (Qwen3-VL-8B
vision tower), `ltx25_22b` (LTX-2.5), `vggt_1b` (VGGT-1B), `cosmos25_2b` (Cosmos-Predict2.5-2B post-trained).

## 0. Labels (shared with the native-predictor experiment)
```bash
cd code/interventions_editors/pooled/labels
python make_labels.py          # -> labels_genesis_v1.csv/.json (released copy: manifests/interventions_editors/)
```

## 1. Fixed future readout heads (Genesis main set; also used by Table 5 "Genesis" columns)
Per model (diffusion models LTX-2.5 / Cosmos additionally run the `sigstar` stage after `e0`):
```bash
cd code/interventions_editors/pooled/readout
python -I run_readout.py --model <model> --stage e0          # all layers, PCA16 + ridge, layer/alpha chosen on validation, refit train+val
python -I run_readout.py --model <model> --stage sigstar     # ltx25_22b, cosmos25_2b only (noise level selection)
python -I ../edits/fixed_readout_edits.py --model <model>    # also creates readouts_extra (|future angle| heads + edited-variable heads)
```
Outputs: `OUTPUT_ROOT/paper_runs_20261105/results/genesis_main/readouts/<model>/{readouts,readouts_extra}/<task>_<seed>_pca16_ordered_target/<target>/`.
Released: `readouts/interventions_editors/fixed_future_heads/`.

## 2. Graded deletion / exchange with fixed readouts (Table 21 except "PCA16 full random"; Figure 6(a)(b))
```bash
cd code/interventions_editors/pooled/edits
for m in dinov3_vitl16 vjepa21_vitl qwen3vl_8b_vis vggt_1b ltx25_22b cosmos25_2b; do python -I graded_edits.py --model $m; done
python -I graded_edits_global_permutation.py --models dinov3_vitl16,vjepa21_vitl,qwen3vl_8b_vis,vggt_1b,ltx25_22b,cosmos25_2b
python -I graded_edits_tables.py      # -> per_seed_long_table.csv, seed_mean_table.csv (released in predictions/interventions_editors/pooled/)
```
Outputs: `results/pooled_interventions/main/heads/<model>/<cell>/{future_head.npz,leace.npz,readability_heads.npz,controls.npz}`
(released as `editors/pooled_leace/` and `readouts/interventions_editors/fixed_*_heads/`) and
`results/pooled_interventions/main/<model>/<cell>/{summary.json,perm_global.json,dose_long.csv,predictions.npz}`
(released in `predictions/interventions_editors/pooled/main/`).

## 3. PCA16 full-space random control (Table 21 "PCA16 full random")
Computed from the saved PCA16 coordinates (no features needed):
```bash
cd code/interventions_editors/pooled/edits
python run_random_controls_saved_coordinates.py      # -> paper_runs_20261108_night/res/random_controls/old_window_savedz/<model>/<cell>/summary.json
python random_controls_tables.py                     # -> deletion_seed_mean.csv; Table 21 uses window=old_window_savedz, kind=random_full, alpha=1
```
The raw-feature-space random control (`random_raw`, not printed) additionally needs re-extracted layer features and the
night-run feature loader (`run_random_controls_raw_space.py --model <m> --win old`, loader dir in `NIGHT_FEATURE_LOADER_DIR`,
shared with the observation-controls code).

## 4. Native V-JEPA 2.1-L predictor interventions (Table 22, Figure 6(c))
See `native/RUN_COMMANDS_native.md`.

## 5. Decorrelated supplement (data generation)
```bash
conda activate genesis_sim2          # created by decorrelated_supplement/make_env_genesis_sim2_fallback.sh (genesis-world 1.3.3)
cd code/interventions_editors/decorrelated_supplement
python build_plan.py                 # -> plan_decorrelated.json (random seed 20261105)
python generate_decorrelated.py --shard k/n    # -> data/<task>/<episode_id>/{video.npz,states.npz,...}
python build_manifest.py             # -> manifest_decorrelated.json, labels_decorrelated.csv/.json
```
Released manifests: `manifests/interventions_editors/decorrelated_supplement/`.

## 6. Figures (reconstructed plotting scripts; the original plotting scripts were not found)
```bash
cd code/interventions_editors/figures
python make_figure6ab_data.py && python plot_figure6ab.py     # Figure 6(a)(b)
python plot_figure6c.py                                       # Figure 6(c)
```

## 7. Replay from released files
```bash
python replay/interventions_editors/replay_pooled_level1.py
python replay/interventions_editors/replay_pooled_level2.py --out /tmp/replay_pooled --write-exchange
python replay/interventions_editors/native/replay_native_level1.py
python replay/interventions_editors/native/replay_native_level2.py
```
