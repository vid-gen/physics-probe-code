# Genesis physical states and dynamical parameters: run commands

Covers Table 4 (main-text Genesis summary), Table 13 (all 26 per-target scores), Table 14 (motion-direction
angular error), Table 8 (Genesis scenarios) and the numbers quoted in Sec. 4 "Physical States and Dynamical
Factors" and Appendix C / F.2.

## Environment variables
All absolute paths of the original runs were replaced by environment variables:

| variable | meaning |
|---|---|
| `DATA_ROOT` | directory that contains the original Genesis data package (`Genesis_受控实验对应包_20261009/`, folder name as distributed: `01_数据/`, `03_代码与协议/`, `04_索引与验收/`) and the model weight cache `cache/hf/modelscope/models/`. The first-round pipeline also writes `DATA_ROOT/first_round/features/genesis/<config>/<group>/<episode>.npz`. |
| `OUTPUT_ROOT` | output root; `OUTPUT_ROOT/first_round` must contain (or link) `src/` = `first_round_pipeline/src` of this release. The re-extraction run writes `OUTPUT_ROOT/rerun_20261105/{features,results}/...`. |
| `MODEL_ROOT` | `MODEL_ROOT/weights_manifests/weights_manifest_genesis_<family>.json` (weight-file records, see `MODEL_SOURCES.*` at the release root) and other model files. |
| `CODE_ROOT` | this directory (`code/genesis_states_dynamics`). |

From the repository root, follow the [artifact guide](../../ARTIFACTS.md) to install `raw-genesis-main-001.zip` (all 1,332 clips, masks and simulator states), `manifests-001.zip` (sample definitions and grouped partitions), and `readouts-genesis-states-dynamics-001.zip` if using the released heads. Set `DATA_ROOT` to the absolute path of `data/genesis/` inside your checkout. Each sample's `video_path` and `states_path` in `GENESIS_SAMPLES.csv` are relative to the repository root. The Table 14 held-out direction clips are part of this main archive.

The archived loaders read `Genesis_受控实验对应包_20261009/04_索引与验收/原始锁定清单.json`. When a loader imports protocol code from `03_代码与协议/`, make the corresponding code in this area's `data_generation/` available at that path. A portable CSV index for the same rows is `manifests/genesis_states_dynamics/genesis_main_manifest.csv`.

Layer indexing: every readout `summary.json` stores `setting.layer` counted from 1; the corresponding index into
`feature_axis.json` (or into the block list of the encoder) is `setting.layer - 1`.

## 0. Optional simulation from scratch (Table 8, Appendix C)
Environment: a Python environment with `genesis-world` (the later Genesis supplements on this cluster used
genesis-world 1.3.3; the version used for the original 1,332-trajectory collection is not recorded in the package).
```
cd data_generation/high_contrast_motion
python plan.py                 # writes plan.json / view_plan.json: groups, branches, generating parameters and the three partitions (rng 20260918041)
python generate.py             # Genesis rigid-body simulation + rendering (32 fps, 384x384, dt=1/256, 8 substeps per frame)
python repair_visibility_g019.py   # pre-registered visibility check: re-plans one failing group (archives the failed output), then re-run generate.py
python labels.py               # end / mean / parameter labels from states.npz (labels.json)
cd ../heldout_motion_directions
python plan.py && python generate.py   # 128 extra direction trajectories with held-out angles (fixed test set of all partitions)
```
Seeds: Genesis `gs.init(seed=2026091842)`; partition seeds 91801/91802/91803 (group-level split, ~1/2 train, 1/4 val, 1/4 test per scenario).
To inspect the scenario counts in Table 8, count main-set rows in `GENESIS_SAMPLES.csv` grouped by `task`. Count distinct `group` values within each task for the base-condition counts.

## 1. Table 4 / Table 13 (first-round readouts of 10 models)
Readout protocol (identical for all 10 models; `data_generation/high_contrast_motion/readouts.py:run_feature`):
per target, per partition seed: standardize on train, PCA to 16 components, ridge with alpha in {1e-3,...,1e3};
layer (and noise level for generative models) and alpha selected by validation MSE; preprocessing and ridge refitted on
train+val; evaluated once on test. Table value = mean test R2 over the three partitions.

### 1a. Feature extraction
| model (paper column) | config id | conda env | command (cwd = `first_round_pipeline`, `PYTHONPATH=src`) |
|---|---|---|---|
| WoW-1 1.3B (no image conditioning) | `wow_1p3b` | `wow_probe` | `python scripts/genesis/wan_wow/run_ew.py --row wow_1p3b --group e0 --modes ordered --sigma all` |
| Cosmos-Predict2.5-2B (post-trained) | `cosmos25_2b` | `cosmos_probe` | `python scripts/genesis/cosmos/extract_cosmos_genesis.py --model cosmos25_2b --group e0 --modes ordered --sigmas all` |
| MiniMax-H3 | `minimax_h3` | `v2f_diffusion` | `python scripts/minimax_h3/run_genesis.py --group e0 --modes ordered --part 0/2` (and `--part 1/2`) |
| VGGT-1B | `vggt_1b_frame` | `diffusion_encoder` | `python -I scripts/genesis/image_encoders/extract_ei2.py --model vggt_1b` |
| SAM3 | `sam3_frame` | `diffusion_encoder` | `python -I scripts/genesis/image_encoders/extract_ei2.py --model sam3` |
| MoGe-2 ViT-L | `moge2_vitl_frame` | `diffusion_encoder` | `python -I scripts/genesis/image_encoders/extract_ei2.py --model moge2_vitl` |
| DINOv3 ViT-L/16 | `dinov3_vitl16_frame` | `diffusion_encoder` | `python -I scripts/genesis/image_encoders/extract_ei2.py --model dinov3_vitl16` |
| V-JEPA 2 ViT-g (256-px checkpoint) | `vjepa2_vitg_256` | `vjepa_probe` | `cd video_encoder_pipeline/exp_genesis/extract && python extract_genesis.py --ckpt vjepa2_vitg_256 --dataset main --shard k/N` |
| VideoMAEv2 ViT-g | `videomaev2_g` | `vjepa_probe` | same, `--ckpt videomaev2_g` |
| Qwen3-VL-8B vision tower (pre-merger) | `qwen3vl_8b_vis` | `vjepa_probe` | same, `--ckpt qwen3vl_8b_vis` |

Inputs: visible prefix of each trajectory (33 source frames; free fall 17); video generative models take the native
33-frame clip at 384 px with noise levels {0, 0.150, 0.255, 0.420, 0.671} (4 noise draws averaged); video encoders take 32
uniformly sampled frames at 384 px (VideoMAEv2 392); image encoders take 32 frames one by one (VGGT 518, SAM3 1008,
MoGe-2 378, DINOv3 384) and average over frames. Features are target-mask-weighted token means ("target" pooling);
the direction scenario uses "delta" pooling (second-half minus first-half mean).

### 1b. Readouts
* Models of the generative / image-encoder pipeline (WoW-1, Cosmos, MiniMax-H3, VGGT, SAM3, MoGe-2, DINOv3), env `diffusion_encoder`, CPU:
  `python scripts/genesis/er_readout.py --model <config id> --stage e0` (noise level and layer selected jointly on validation).
* Video encoders (V-JEPA 2 ViT-g, VideoMAEv2 ViT-g, Qwen3-VL-8B), env `diffusion_encoder`, GPU fp64 port of the same procedure:
  `cd video_encoder_pipeline/exp_genesis/readout && python run_main.py --ckpt <config id>`
* These runs generate per-target predictions, selection grids and scores. The published ZIP installs the heads for arXiv Tables 4 and 13 under `readouts/genesis_states_dynamics/table3_table14_first_round/`.
* Table assembly: Table 13 = mean of the three partition test R2 values; Table 4 = 11 of the 26 targets;
  group ranks = rank of the mean per-target rank (ties: average rank per target; tied group means share the best rank),
  computed from the printed three-decimal values. For the archived aggregation script, see section 3.

## 2. Table 14 (motion direction, six-model re-extraction)
Six models were re-extracted with the same protocol (DINOv3 ViT-L/16, V-JEPA 2.1 ViT-L, Qwen3-VL-8B vision tower, VGGT-1B,
LTX-2.5, Cosmos-Predict2.5-2B). Code: `rerun_pipeline/` (cwd `rerun_pipeline/extract_c` or `rerun_pipeline/readout`).
```
# extraction (one of)
python -I extract_ei2_T.py --model dinov3_vitl16 --shard 0/2          # env diffusion_encoder (also vggt_1b)
python extract_cosmos_T.py --model cosmos25_2b --group e0 --modes ordered --sigmas all --shard 0/4   # env cosmos_probe
python run_ltx_genesis_T.py --group e0 --modes ordered --sigma all --shard 0/4                         # env ltx25_probe
cd ../venc_code/exp_genesis/extract && python extract_genesis.py --ckpt vjepa21_vitl --dataset main --shard 0/2   # env vjepa_probe (also qwen3vl_8b_vis); this copy stores fp16 features under OUTPUT_ROOT/rerun_20261105/features/genesis; venc_code/venc/ is identical to video_encoder_pipeline/venc/
# readout (env diffusion_encoder)
python -I run_readout.py --model <model> --stage e0
# point estimate and 95% CI: group bootstrap of the test set, 1000 replicates, numpy default_rng(20261105)
python analysis/p15_ci.py --models vjepa21_vitl,qwen3vl_8b_vis,dinov3_vitl16,vggt_1b,cosmos25_2b,ltx25_22b
```
Direction readout: ridge on PCA16 features predicts (cos, sin) of the horizontal direction angle; angular error =
|wrapped(atan2(pred) - atan2(truth))|; 128 fixed test trajectories with held-out angles; 64 train / 32 val per partition.
The published ZIP installs the direction heads for arXiv Table 14 under `readouts/genesis_states_dynamics/table15_direction/`. The readout and bootstrap steps above produce the predictions and paper metrics.

## 3. Recompute from generated outputs

The archived `replay/genesis_states_dynamics/replay_level1.py` reads per-sample CSVs at `predictions/genesis_states_dynamics/table4_table13_per_sample_predictions.csv` and `predictions/genesis_states_dynamics/table14_direction_per_sample_predictions.csv`. Prepare these files from the outputs of sections 1 and 2 before using that script. For an immediate CPU installation check using bundled data, follow the [repository README](../../README.md).
