# Run commands: physical events, Physion++, Genesis future states, native depth

Area covered: Table 5 (IntPhys2, SSv2 collisions, Genesis future states), Table 9 and Table 16 (Physion++),
Table 18 (IntPhys2 temporal readouts), Table 23 (native Video Depth Anything), Figures 7-10 (IntPhys2 PCA),
and the corresponding numbers in Sec. 4 and Appendix F.

Paths below are relative to the release root `R` (the folder that contains `code/`, `readouts/`, ...).
Environment variables used by the code:

| variable | meaning |
|---|---|
| `DATA_ROOT` | datasets (IntPhys2 frame caches under `$DATA_ROOT/intphys_frames`, SSv2 under `$DATA_ROOT/ssv2`, Physion++, Bonn/TUM) |
| `MODEL_ROOT` | encoder weights / HF cache (see `MODEL_SOURCES.md`) |
| `OUTPUT_ROOT` | features, readout outputs, logs (default `./outputs`) |
| `PROBE_REPO` | shared research-code tree used by the feature extractors (model builders, `mass_probe.genesis`, `mass_probe.v2_fair`, `scripts/h3_ltx25/ltx`); a vendored copy ships in `code/visual_properties_layers_scale/probe_repo` |
| `PROJECT_ROOT` | root of the original project layout for the extraction wrappers (contains `data/manifests`, `data/intphys_frames`) |
| `VGGT_SRC` | official VGGT repository checkout at commit a288dd0 |
| `INTPHYS_MANIFEST_DIR` | optional; defaults to `manifests/events_physion_depth/intphys` |

Conda environments (versions in `env/`): `diffusion_encoder` (IntPhys v3 readout, SSv2 readout, DINOv3/VGGT per-frame extraction, replay),
`vjepa_probe` (V-JEPA 2.1 / Qwen3-VL / VideoMAEv2 extraction), `cosmos_probe` (Cosmos-Predict2.5 extraction),
`ltx25_probe` (LTX-2.5 extraction), `videoprism_jax` (VideoPrism, Physion++ only).
Always limit threads: `export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`.

## 1. IntPhys2 (Table 5 IntPhys2 columns, Table 18, Figures 7-10)

Protocol: IntPhys v3 readout. Main evaluation set = IntPhys2 Main, 1,012 clips (253 quadruplets of 2 possible + 2 impossible clips);
IntPhys 2019 dev (360 clips) is auxiliary. 5 outer folds grouped by quadruplet x 3 repetition seeds (0, 1, 2), splits in
`manifests/events_physion_depth/intphys/intphys_splits_v1.json` (`intphys2/sgkf5_seed{0,1,2}`). Layer, noise level, pooling and
hyper-parameters are selected in the inner folds of each outer training fold. Inner initialization seed 0; 200 max epochs, patience 20;
2,000 group bootstrap draws.

### 1a. Feature extraction (GPU; one row = one model)
```bash
source ~/miniforge3/etc/profile.d/conda.sh
cd code/events_physion_depth/intphys
# DINOv3 ViT-L/16 and VGGT-1B (per-frame encoders, 32 of 65 cached frames), env diffusion_encoder
conda activate diffusion_encoder
python extract_t04.py --row dinov3_vitl16_frame --shard 1/2      # and --shard 2/2
python extract_t04.py --row vggt_1b_frame --shard 1/4            # ... 4/4
# V-JEPA 2.1 ViT-L and Qwen3-VL-8B vision tower (pre-merger), env vjepa_probe
conda activate vjepa_probe
python extract_intphys.py --ckpt vjepa21_vitl --shard 1/2 --log $OUTPUT_ROOT/logs/intphys/vjepa21_vitl_x1of2.jsonl
python extract_intphys.py --ckpt qwen3vl_8b_vis --shard 1/2 --log $OUTPUT_ROOT/logs/intphys/qwen3vl_8b_vis_x1of2.jsonl
# Cosmos-Predict2.5-2B post-trained (sigma 0 / 0.255 / 0.671, K=4 noise draws), env cosmos_probe
conda activate cosmos_probe
python extract_t03.py --row cosmos25_2b --shard 1/4              # ... 4/4
# LTX-2.5 (all 48 blocks, sigma 0 / 0.255 / 0.671), env ltx25_probe
conda activate ltx25_probe
python extract_ltx.py --shard 1/2                                # and 2/2
```
Features are written to `$OUTPUT_ROOT/features/intphys2/<row>/main/*.npz`. Note: the extractors import model builders from
`$PROBE_REPO` (see the table above); `extractors/` holds the IntPhys-specific drivers (frame extractor, video-generator extractor, LTX driver).

### 1b. Frozen v3 readout (named file `run_readout_v3.py`; GPU, about 140 GB host RAM for the large rows - run on a batch node only)
```bash
conda activate diffusion_encoder
cd code/events_physion_depth/intphys
export C_FIT_PEAK_GB=20                       # caps the adaptive batched-fit memory; per row: DINOv3 20, VGGT 30, V-JEPA 2.1 46, Qwen3-VL 26, Cosmos 26, LTX 26
# export C_LAZY_STORE=1                       # LTX-2.5 and Cosmos only: disk-backed feature store (bitwise-identical numerics)
python -u run_readout_v3.py --row dinov3_vitl16_frame \
    --features-directory $OUTPUT_ROOT/features/intphys2/dinov3_vitl16_frame/main --budget-seconds 5400
# exit code 75 = time budget reached; rerun the same command to resume from checkpoints (the original runs looped up to 30 attempts)
python summarize_intphys.py                   # writes $OUTPUT_ROOT/results/main_models/intphys_v3_table.csv
```
Outputs under `$OUTPUT_ROOT/intphys_vroot/diffusion_encoder/results/intphys_v3/<row>/`: `metrics.json`, `per_law.csv`,
`oof_predictions.csv`, `selected.json`, `head_weights/` (one file per head x seed x outer fold). Seeds 0, 1, 2 are the defaults.
The script originally checked the SHA-1 of the readout sources against the frozen version string
`v3:02a5f6c2cd50632552927f4d241f188538c58e3f`; the released sources differ only in path handling and comments, so the check
is optional here (`INTPHYS_V3_EXPECTED_VERSION`).

Table numbers: Table 5 IntPhys2 = head `R2-LSE`, per-law AUROC (`per_law.csv`, difficulty `ALL`), mean of 3 seeds;
Table 18 = `metrics.json` `results["intphys2/main/<head>"]["mean"]["auroc"]` for R0 (Mean linear), R1 (Stats MLP), R2-LSE (LSE), R3 (Attention).

Loading a released head: `python load_head.py readouts/events_physion_depth/intphys/<row>/head_weights/intphys2/main/<file>.pt`.

### 1c. PCA data and Figures 7-10
```bash
conda activate diffusion_encoder
cd code/events_physion_depth/intphys_pca
python pool_intphys.py --row vjepa21_vitl     # per row: time-mean / |delta| pooling of all stored layers (needs the extracted features)
python build_pca_data.py                      # z-score, PCA(50, random_state 0), t-SNE; writes $OUTPUT_ROOT/intphys2_pca_features
cd ../figures
python plot_intphys2_pca.py                   # reconstructed plotting script; reads figureNN_intphys2_pca_<law>_data.csv
```
`viz_intphys2_earlier.py` is the earlier (pre-paper) PCA / t-SNE figure script whose recipe `build_pca_data.py` reuses.

## 2. SSv2 observed collisions (Table 5 Coll. column)

Data: `manifests/events_physion_depth/ssv2/` (`splits.csv`: train 1,600 / dev 320 / test 400 video ids, rule-based weak labels;
`manifest.csv`, `excluded_ids.csv`, `splits_meta.json`). Data preparation scripts: `ssv2/data_prep/{extract_videos,make_splits,verify_and_frames}.py`
(frames resampled to 32 / 33 frames, 384 x 384).

```bash
source ~/miniforge3/etc/profile.d/conda.sh
cd code/events_physion_depth/ssv2
# features
conda activate vjepa_probe;      python wrappers_venc/extract_venc_ssv2.py --ckpt vjepa21_vitl --shard 1/2      # also qwen3vl_8b_vis
conda activate diffusion_encoder; python wrappers_frame_gen/extract_frame_ssv2.py --row dinov3_vitl16_frame --shard 1/2   # also vggt_1b_frame (6 shards)
conda activate ltx25_probe;      python wrappers_frame_gen/extract_gen_ssv2.py --row ltx25_22b --shard 1/2
conda activate cosmos_probe;     SSV2_PROJECT_ROOT=<ssv2 working dir> python extract/extract_ssv2.py --row cosmos25_2b_post
# readout (named file readout_ssv2.py; R0 linear -> R1 stats MLP -> R3 attention), env diffusion_encoder
conda activate diffusion_encoder
python run_readout.py dinov3_vitl16_frame --device cuda      # wrapper: feature dir, results root and splits from OUTPUT_ROOT / manifests
python readout/readout_ssv2.py --row cosmos25_2b_post --head R0 --run-remaining --device cuda \
    --splits ../../../manifests/events_physion_depth/ssv2/splits.csv \
    --feature-dir $OUTPUT_ROOT/features/ssv2/cosmos25_2b_post --results-root $OUTPUT_ROOT/results/ssv2
```
Fixed settings (defaults of `readout_ssv2.py`): training seeds 20261015/16/17, C grid 1e-3..10 for R0, AdamW lr 1e-3, wd 1e-2,
batch 32, up to 200 epochs, dev-AUROC patience 20, 1,000 bootstrap draws with seed 20261018. Table 5 uses the R3 (attention) ensemble test AUROC.

To evaluate the released Table 5 head on regenerated SSv2 features, install the archives selected by `python tools/prepare_experiment.py collision --model dinov3_vitl16_frame --install`. Run from the repository root with the `diffusion_encoder` environment and set `feature_dir` to the directory produced by the extractor:

```bash
feature_dir="$OUTPUT_ROOT/features/ssv2/dinov3_vitl16_frame"
python code/events_physion_depth/ssv2/readout/readout_ssv2.py \
    --row dinov3_vitl16_frame --head R3 --reuse-selected \
    --selected-root readouts/events_physion_depth/ssv2 \
    --feature-dir "$feature_dir" --splits manifests/events_physion_depth/ssv2/splits.csv \
    --results-root "$OUTPUT_ROOT/results/ssv2_reused" --no-cache
```

The weights and per-seed/ensemble thresholds come from the selected `R3_selection.pt` and `R3_selection.json`. The result file is `$OUTPUT_ROOT/results/ssv2_reused/dinov3_vitl16_frame/R3_reused.json`.

<a id="genesis-future"></a>

## 3. Genesis future states (Table 5 Disp. / Ang. / Rot.)

Disp. measures future displacement in the mass scene. Ang. and Rot. measure future angular velocity and signed accumulated rotation in the rotation scene. Each reported value averages held-out test R² across the grouped splits 91801, 91802 and 91803.

### DINOv3 ViT-L/16

**1. Install the extractor.** From the repository root, create a Python 3.12 environment. On Linux, run:

```bash
python3.12 -m venv .venv-dino
source .venv-dino/bin/activate
```

In Windows PowerShell, run `py -3.12 -m venv .venv-dino` and `.\.venv-dino\Scripts\Activate.ps1`. Use the [PyTorch installer](https://pytorch.org/get-started/locally/) to install torch and torchvision for your operating system and CUDA driver. Then install the extractor dependencies and confirm both GPU checks print `True`.

```sh
python -m pip install -r requirements-dinov3-future.txt
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
```

**2. Prepare the inputs.** Install the main Genesis videos and fitted future heads. Request access to the [official DINOv3 checkpoint](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m), sign in with the approved account, and download the recorded weight revision.

```sh
python tools/prepare_experiment.py genesis-future --model dinov3_vitl16 --install
hf auth login
hf download facebook/dinov3-vitl16-pretrain-lvd1689m config.json model.safetensors --revision ea8dc2863c51be0a264bab82070e3e8836b02d51 --local-dir models/dinov3-vitl16
```

**3. Extract and score.** Run all three targets together, then open `outputs/dinov3-future/metrics.csv` for each target's test R² by split and its three-split mean. `predictions.csv` in the same directory contains the per-episode predictions.

```sh
python tools/reproduce_dinov3_future.py run --weights models/dinov3-vitl16 --device cuda
```

To run a single target, add `--target displacement`, `--target angular-velocity` or `--target rotation` and choose an output directory with `--output`. To retrain the heads from extracted features, follow [fixed future readout training](../interventions_editors/RUN_COMMANDS.md).

## 4. Archived CPU aggregations

Use these after regenerating predictions and assembling them in the locations read by each replay script. The IntPhys2 PCA replay also consumes pooled features. For example, the historical Genesis replay expects the per-video `future_head_predictions_all_rows.npz` file for each model, scene, target and split in `readouts/interventions_editors/fixed_future_heads/`. Downloaded head weights alone supply no per-video scores. For a self-contained CPU example, follow the [README](../../README.md).

```bash
conda activate diffusion_encoder
python replay/events_physion_depth/replay_intphys.py         # Table 5 IntPhys2 + Table 18 (48 cells)
python replay/events_physion_depth/replay_ssv2.py            # Table 5 SSv2 (6 cells)
python replay/events_physion_depth/replay_genesis_future.py  # Table 5 Genesis future (18 cells)
python replay/events_physion_depth/replay_intphys_pca.py     # Figures 7-10 labels, appendix PCA numbers, PCA refit (level 2)
```
Physion++ and depth replays: see sections 5 and 6.

## 5. Run commands: Physion++ (Tables 9 and 16)

Environment variables: `DATA_ROOT` (datasets; Physion++ under `$DATA_ROOT/physionpp`), `MODEL_ROOT` (encoder weights under
`$MODEL_ROOT/venc_weights/<ckpt>`), `OUTPUT_ROOT` (features under `$OUTPUT_ROOT/features_venc/physionpp`, readouts under
`$OUTPUT_ROOT/physionpp_results`), `VJEPA2_REPO` (official V-JEPA 2 repo at commit 204698b, V-JEPA 2.1 only),
`VIDEOMAEV2_REPO` (official VideoMAEv2 repo at commit 29eab1e). Code root: `C=code/events_physion_depth/physion`.
Conda environments: `vjepa_probe` (data preparation, V-JEPA 2/2.1, VideoMAEv2, Qwen3-VL extraction, all readouts),
`videoprism_jax` (VideoPrism extraction). Package versions: `env/`.

```bash
# 1. data (once)
bash $C/scripts/download_physionpp.sh                       # -> $DATA_ROOT/physionpp/raw/*.zip ; unzip into $DATA_ROOT/physionpp/extracted/{readout,test,human}
mkdir -p /tmp/nopy && cd /tmp/nopy                             # run the pkl readers from a directory without .py files
python -I $C/scripts/extract_meta.py readout $DATA_ROOT/physionpp/extracted/readout $DATA_ROOT/physionpp/meta --workers 8
python -I $C/scripts/extract_meta.py test    $DATA_ROOT/physionpp/extracted/test    $DATA_ROOT/physionpp/meta --workers 8
python -I $C/scripts/prep_frames.py readout $DATA_ROOT/physionpp/extracted/readout $DATA_ROOT/physionpp --workers 8
python -I $C/scripts/prep_frames.py test    $DATA_ROOT/physionpp/extracted/test    $DATA_ROOT/physionpp --workers 8
python -I $C/scripts/build_trials.py $DATA_ROOT/physionpp   # -> meta/trials.parquet (released: manifests/events_physion_depth/physion/trials.parquet)

# 2. features, one checkpoint per job (1 GPU; paper rows: vjepa2_vitl_256, vjepa21_vitl, videomaev2_g, videoprism_l, qwen3vl_8b_vis)
conda activate vjepa_probe        # videoprism_l: conda activate videoprism_jax
python $C/extract_physionpp.py --ckpt vjepa2_vitl_256 --splits readout,test

# 3. readout (1 GPU, fp64; deterministic; MLP seeds 20261024-26 only affect the contact task, not used here)
conda activate vjepa_probe
python $C/readout_physionpp.py --ckpt vjepa2_vitl_256 --device cuda   # -> $OUTPUT_ROOT/physionpp_results/vjepa2_vitl_256/{readout.json,preds.parquet,cv_curves.parquet,heads.pt}

# 4. label-only controls (CPU)
python $C/physion_controls.py --trials $DATA_ROOT/physionpp/meta/trials.parquet

# 5. Optional archived aggregation, after preparing the generated predictions at its expected paths (CPU)
python replay/events_physion_depth/physion/replay_physion_level1.py
```
Table 9 = `readout.json` -> `logmass` -> `ridge/best` -> `test_official` (`r2`, `r2_ci`); Table 16 = `speed` -> `ridge/best` ->
`test_official` (`r2`, `r2_scenario_demeaned`). Controls: `logmass_official`, `logmass_from_speed_official`, `speed_official`.


## 6. Run commands: native Video Depth Anything-B (Table 23)

Conda environment: `diffusion_encoder` (versions in `env/`). Variables: `DATA_ROOT` (Bonn sequences under
`$DATA_ROOT/depth/bonn/extracted/rgbd_bonn_<seq>`, TUM under `$DATA_ROOT/depth/tum/extracted/rgbd_dataset_freiburg3_<seq>`),
`MODEL_ROOT` (checkpoint at `$MODEL_ROOT/hf/misc/video_depth_anything_base_7231d0c/video_depth_anything_vitb.pth`),
`VN_OUT` (output root, default `$OUTPUT_ROOT/vda_native_out`), `VDA_REPO` (clone of the official repository at
4f5ae23172ba60fd7bc11ef671cca678842c7072), `VDA_RUNTIME_PKGS` (`pip install --target <dir> einops==0.4.1 easydict`).
Code root: `C=code/events_physion_depth/depth`. Each inference/evaluation call needs 1 GPU (<=10 GB).

```bash
conda activate diffusion_encoder
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1
for v_s in bonn_lit:{balloon2,crowd2,crowd3,person_tracking,synchronous} bonn_full:{balloon2,crowd2,crowd3,person_tracking,synchronous} \
           tum_full:{sitting_xyz,walking_halfsphere,walking_static,walking_xyz}; do
  v=${v_s%%:*}; s=${v_s#*:}
  python $C/vn_infer.py --variant $v --seq $s      # 9 settings; shuffle seeds 0,1,2 = np.random.default_rng(seed).permutation
  python $C/vn_eval.py  --variant $v --seq $s
done
python $C/vn_aggregate_core.py --csv $VN_OUT/summary.csv --means $VN_OUT/dataset_means.csv
python $C/test_vn.py                                   # CPU unit test
python replay/events_physion_depth/depth/replay_depth_level1.py   # optional archived aggregation, after preparing the generated per-sequence/per-frame metrics
```
