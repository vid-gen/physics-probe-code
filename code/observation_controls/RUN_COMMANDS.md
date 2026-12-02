# Run commands: observation controls (Figure 5, Table 19)

All commands below are the ones executed for the paper (exported verbatim, sanitised, in `executed_task_scripts/`, one file per
queued task: 520 scripts). This file groups them by stage. Paths are relative to `project/`, which mirrors the original project layout.

For feature extraction, select the main, viewpoint, new-shape or material Genesis inputs for your condition in the [artifact guide](../../ARTIFACTS.md). The original render commands below are optional when you use the released videos. The ready-to-run CPU replay is in section 5.

## Environment and paths
- `DATA_ROOT`: the project root. In the original runs code, data packages and run outputs lived side by side under one root. To rerun,
  create a root that contains (a) the contents of `project/` (code), (b) the Genesis data packages under the names used here
  (`genesis_controlled_pack/`, `genesis_extension_pack/`, `genesis_new_shapes_pack/`, `genesis_material_pack/`; sub-folders
  `01_data`, `02_labels_and_splits`, `03_code_and_protocol`, `04_index_and_audit`), and set `export DATA_ROOT=<that root>`.
  Features are written to `$DATA_ROOT/<run>/features/` and results to `$DATA_ROOT/<run>/results/` (this is the OUTPUT location).
- `MODEL_ROOT`: model checkpoints. The extraction library resolves checkpoints under `$MASS_PROBE_ROOT/cache/hf/{hub,modelscope}/...`
  (`MASS_PROBE_ROOT` defaults to `DATA_ROOT`), i.e. `MODEL_ROOT = $MASS_PROBE_ROOT/cache/hf`; the weights manifests
  `project/dinov3/core/env_setup/weights_manifest_genesis_*.json` list the model files used (paths written as `<MODEL_ROOT>/...`);
  sources and revisions: R/MODEL_SOURCES.md.
- `CONDA_ROOT`: conda installation; environments: `diffusion_encoder` (per-frame DINOv3-L / VGGT-1B features, all readouts),
  `vjepa_probe` (V-JEPA 2.1-L and Qwen3-VL-8B vision-tower features), `ltx25_probe` (LTX-2.5), `cosmos_probe` (Cosmos-Predict2.5-2B),
  `genesis_sim2` (Genesis rendering). Versions: R/env/.
- `bin/memwatch.sh` (in each run folder) only wraps a command with a memory watchdog; `bin/runner.py` is the queue runner that executed the
  task scripts (one task per GPU slot). Running a task script by hand is equivalent.
- Seeds: grouped splits 91801 / 91802 / 91803; MLP init seed = split seed + layer index + 1; block shuffle `default_rng(92321)`;
  new-shape plan seed 20261107; material plan seed 20261109.
- Model names: dinov3_vitl16, vjepa21_vitl, qwen3vl_8b_vis, vggt_1b, ltx25_22b, cosmos25_2b. Tasks (batches): mass, friction, kinematics.

## 1. Main set: Original, first frame, last frame, two-frame block shuffle (run folder `paper_runs_20261108_night`)
```
# labels recomputed over the 32/33-frame windows (env diffusion_encoder or vjepa_probe)
cd paper_runs_20261108_night/temporal_controls/labels && python -I make_labels_window.py
# features (examples; full list: executed_task_scripts/paper_runs_20261108_night/0_temporal_*.sh)
cd paper_runs_20261108_night/temporal_controls/extract
python -I perframe.py --model dinov3_vitl16 --shard 0/3                       # env diffusion_encoder; also vggt_1b (8 shards)
P_WIN=w32 python -B venc_win.py --ckpt vjepa21_vitl --dataset main --tasks mass,friction,kinematics --modes ordered,static,terminal,shuffle \
    --out-root $DATA_ROOT/paper_runs_20261108_night/features/genesis_main          # env vjepa_probe; also qwen3vl_8b_vis
P_WIN=w33 python run_ltx_genesis_P.py --group e0 --modes ordered --sigma selected --shard 0/4        # env ltx25_probe
P_WIN=w33 python -I extract_cosmos_P.py --model cosmos25_2b --group e0 --modes ordered --sigmas selected --shard 0/4   # env cosmos_probe
# readouts (env diffusion_encoder): every layer, 3 splits, ridge + MLP; then Fixed; then the table
cd paper_runs_20261108_night/temporal_controls/readout
python -I genesis_tc.py --model <model> --stage check
python -I genesis_tc.py --model <model> --stage anchor                     # reproduces the previous round (sanity gate)
python -I genesis_tc.py --model <model> --stage run --task <mass|friction|kinematics> --cond <ordered|static|terminal|shuffle>
python -I genesis_tc.py --model <model> --stage fixed --task <mass|friction|kinematics>
python -I summary_tc.py                                                     # -> results/genesis_temporal/{cells.csv,selected_layers.csv,summary.txt}
```

## 2. New shapes: box and cylinder (run folder `paper_runs_20261108_night`, data package `genesis_new_shapes_pack`)
```
# data (env genesis_sim2): friction / constant-velocity batches were generated with genesis_new_shapes_pack/03_code_and_protocol
#   (build_plan_shape.py -> generate_shape.py -> build_manifest_shape.py, preview_audit.py); the mass batch with new_shapes/gen:
cd paper_runs_20261108_night/new_shapes/gen
python build_plan_mass_shape.py ...            # -> plan_mass_shape.json (released)
bash run_renders.sh                            # = generate_shape.py --plan plan_mass_shape.json --data $DATA_ROOT/genesis_new_shapes_pack/05_mass_batch_supplement/01_data --shard k/8, k=0..7
python build_manifest_mass_shape.py ...        # see executed_task_scripts/paper_runs_20261108_night/1_shape_mass_render_manifest.sh
cd ../labels && python -I make_labels_shape.py
# features: Q_DATASET=shape Q_WIN=w32|w33 with q_perframe.py / q_venc.py / q_ltx.py / q_cosmos.py (see executed_task_scripts/*/1_shape_*.sh)
cd ../extract && Q_DATASET=shape Q_WIN=w33 python -I q_cosmos.py --model cosmos25_2b --group e0 --modes ordered --sigmas selected --shard 0/2
# readouts (env diffusion_encoder)
cd ../readout
python -I q_shape_lw.py --model <model> --stage refit --task <mass|friction|kinematics> --shape <box|cylinder>
python -I q_shape_lw.py --model <model> --stage fixed           # applies the section-1 normal heads
python -I summary_shape_q.py                                     # -> results/genesis_new_shapes/cells.csv (env vjepa_probe)
```

## 3. Reversal, yaw 35 deg, elevation 15 deg (run folder `paper_runs_20261108b_reverse_view`, camera data from `genesis_extension_pack`)
```
cd paper_runs_20261108b_reverse_view/reverse_viewpoint/extract
V_WIN=w32 V_VIEW=elev15 V_TASKS=mass,friction,kinematics python -I perframe_v.py --model dinov3_vitl16 --shard 0/1
V_WIN=w32 V_VIEW=elev15 python -B venc_v.py --ckpt vjepa21_vitl --dataset main --tasks mass,friction,kinematics --modes ordered --out-root <features>
#   reversal: V_VIEW=orig with --modes reverse; LTX / Cosmos: run_ltx_genesis_V.py / extract_cosmos_V.py with V_WIN=w33
python -I check_camera.py                                        # camera replay check -> results/genesis_reverse_viewpoint/camera_check.json
cd ../readout
python -I v_tc.py --model <model> --stage check|anchor
python -I v_tc.py --model <model> --stage run --task <task> --cond <reverse|yaw35|elev15>
python -I v_tc.py --model <model> --stage fixed --task <task>   # Fixed = section-1 normal heads
python -I v_summary.py                                           # run by tasks/v_finish.sh -> results/genesis_reverse_viewpoint/cells.csv
```
The camera renders themselves come from `project/genesis_extension_pack/03_code_and_protocol/physics_camera_20260923`
(prepare.py -> render.py, protocol.json; pose replay of the saved simulator states).
These archived renderers read `DATA_ROOT` (and optionally `CJK_FONT` for plot fonts). For re-rendering, resolve each `episode_dir` and `l_feature` to its local location before running `render.py` or `check_smoke.py`.

## 4. Synthetic materials (run folder `paper_runs_20261109_genesis_material`, data package `genesis_material_pack`)
```
# data (env genesis_sim2): bash genesis_material_pack/03_code_and_protocol/reproduce.sh prepare|render|audit <absolute output dir>
#   (= build_plan_material.py --groups-a 48 --groups-b 48 --seed 20261109 ; gen_material.py --plan ... --shard i/16 ; audit_material.py)
#   the executed render tasks call the same files from paper_runs_20261109_genesis_material/R/code (identical copy archived in the package)
cd paper_runs_20261109_genesis_material/material_readout/extract
M_SET=<orig|yaw35|elev15|box|cylinder> M_WIN=w32 python -I perframe_m.py ... ; venc_m.py ; M_WIN=w33 run_ltx_genesis_M.py / extract_cosmos_M.py
cd ../readout
python -I m_tc.py --model <model> --stage check|anchor
python -I m_tc.py --model <model> --stage run --cond <normal|static|terminal|shuffle|reverse|yaw35|elev15|box|cylinder>
python -I m_tc.py --model <model> --stage fixed
python -I m_baselines.py ; python -I m_summary.py                 # pixel / motion baselines; results/genesis_material/cells.csv
python -I m_sens.py --model <model> --cond cylinder --exclude-groups 4,6,12,15,22,23,28,38,41,43,47 --self-check   # robustness check (not in the paper)
```

## 5. Recalculate Table 19 and Figure 5 (CPU)

From the repository root, run the bundled example:

```bash
python examples/replay_observation_controls.py --output-dir outputs/observation_demo
```

`summary.json` and `comparisons.csv` report the recomputed results. The inputs are bundled with this example. The reconstructed plotting script `figures/plot_figure5.py` separately expects prediction files under `predictions/observation_controls/`.
