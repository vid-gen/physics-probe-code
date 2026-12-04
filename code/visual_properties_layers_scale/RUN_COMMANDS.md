# Run commands: visual object properties, readout type, layer-wise probes and model scale

All commands assume `source code/visual_properties_layers_scale/env.sh` (defines `VPLS_CODE`, `PROBE_REPO`, `DATA_ROOT`,
`MODEL_ROOT`, `OUTPUT_ROOT`, `CANON_ROOT`, `GENESIS_CODE`, `VGGT_SRC`, `CONDA_SH`). Commands were reconstructed from the original
queue task files, driver scripts and logs; only paths were parameterised. Every shell wrapper activates its own conda environment.
GPU commands were run one task per H100; `--part i/n` / `--fold-shard i/10` / `--shard i/n` only split work, results are merged by the
next step.

Conda environments (versions: see `R/env/`): `diffusion_encoder` (image encoders, diffusion models, VGGT, all CPU/GPU readouts),
`vjepa_probe` (V-JEPA 2.1, VideoMAEv2, Qwen3-VL vision tower), `videoprism_jax` (VideoPrism), `ltx25_probe` (LTX-2.5),
`cosmos_probe` (Cosmos-Predict2.5), `wow_probe` (WoW-1).

Randomness: ridge readouts are exact closed-form solutions (deterministic); LDA readouts are deterministic; the bootstrap CIs use
B=2000, seed 0; diffusion / flow feature extraction averages K=4 noise draws with seeds 1000..1003; mass MLP heads use seeds {0,1,2}
(dropout masks are not seeded, so re-runs differ by about 0.003-0.008 on layers that use dropout); material MLP heads use seeds
{0,1,2}; Genesis friction readouts use seeds 91801/91802/91803; the shuffled-label control uses seeds 0..4.

Output directory names. The original runs used internal item names; this release renames them (code and commands below use the new
names). Mapping to the original result directories referenced in PAPER_RESULTS_MAP (source_run_dir):

| this release (under `${OUTPUT_ROOT}/baseline_runs/results/`) | original directory |
|---|---|
| `single_image_v2f` | `results/A_v2f` |
| `single_image_mass_mlp` | `results/A_mass_mlp` |
| `single_image_material_mlp` | `results/A_material_mlp` |
| `single_image_heads_rerun` | `results/A_heads_rerun` |
| `single_image_shuffle_mass` | `results/A_shuffle_mass` |
| `video_encoders_single_image` | `results/P0-1` |
| `mlp_vs_ridge_mass` | `results/P0-4` |
| `random_init_controls` | `results/P1-1` |
| `pixel_baselines` | `results/P1-2` |
| `shuffled_label_control` | `results/P1-3` |
| `bootstrap_ci` | `results/P1-5` |
| `genesis_rerun` (read only, Genesis area) | `results/P0-3` |

Layer-wise results keep their original names (`paper_runs_20261106_layerwise/results/{abo_mass,paco_material,genesis_friction}`);
the DINOv3 size-series summary is written to `temporal_and_shape_controls/results/dinov3_scale_abo_mass` (original directory name was a
Chinese name meaning "DINOv3 scale, ABO mass").

## 0. Released evaluation samples

Use the two material masks in `$PROBE_REPO/data/manifests/` for the paper results. `material_invalid_union_v2.json` fixes the main ABO and PACO sample sets. `material_invalid_union_v2_valid4.json` fixes the sensitivity sample sets that require at least four hard patches. The readout commands below use these files directly for every model.

### ABO images, masks, and frozen manifests

From the repository root, install the original ABO inputs with the [ABO data guide](../../ABO_DATA.md):

```bash
python -m pip install pandas pyarrow Pillow huggingface_hub
python tools/prepare_abo.py --task all --archive-dir /path/to/abo-zips
export DATA_ROOT="$PWD"
export MASS_PROBE_ROOT="$DATA_ROOT"
```

The data root contains `data/ABO_derived/`. The mass set has 2,145 rows, with 2,049 selected by the original `valid` flag. The material set has 3,183 selected images and its original 94,398 pair records. The installer places the frozen Parquet files in `$PROBE_REPO/data/manifests/`. Use their saved assignments and the supplied invalid-instance unions for the paper comparisons.

The ABO data ZIPs are prepared for publication; use local copies until they appear in the artifact repository. The original image and mask bytes are retained. Some historical `my_code` construction modules remain unavailable, including mass-set construction and the SAM3 wrapper. Rebuilding ABO with `23_material_pair_build_abo.py --stage all` still requires those modules. The installation above starts from the saved experiment inputs.

### PACO preparation from source data

PACO media are obtained separately. After setting the environment roots:

```bash
conda activate diffusion_encoder
cd "${PROBE_REPO}"
export PYTHONPATH=src
python scripts/24_material_pair_build_paco.py --stage all
```

For a separate diagnostic on locally extracted models, write the computed mask to your run directory.

```bash
python scripts/v2_fair/e_r_build_invalid_union.py --v2-root "${OUTPUT_ROOT}/probe_repo_features/v2_fair" \
    --expect-models auto --out "${OUTPUT_ROOT}/diagnostics/material_mask.json"
```

## 1. Table 2 / Table 10: single-image ABO mass (ridge) and ABO/PACO material (LDA), 4 candidate layers

### 1a. Image encoders, diffusion models, VGGT, DINOv3 S/B/H+/7B (v2_fair protocol)
```bash
conda activate diffusion_encoder; cd ${PROBE_REPO}; export PYTHONPATH=src MASS_PROBE_ROOT=${DATA_ROOT}
# feature extraction, one model per GPU (models: sam3 siglip2_base_512 moge2_vitl flux_schnell mae_vitl16 vggt_1b
#   dinov3_vits16 dinov3_vitb16 dinov3_vith16plus dinov3_vit7b16 ...; vggt_1b additionally needs PYTHONPATH+=:${VGGT_SRC})
python scripts/v2_fair/00_extract.py --model <model> --task mass136 abo_material paco_material --device cuda:0 --num-workers 4 \
    --out-root ${OUTPUT_ROOT}/probe_repo_features/v2_fair --report ${OUTPUT_ROOT}/logs/<model>_report.json
# readouts (ridge for mass, R3 -> key selection -> R0/R1/R3 for material); output ${OUTPUT_ROOT}/probe_repo_results/v2_fair
python scripts/v2_fair/e_r_run_readout.py --tasks mass --models <m1,m2,...> --features-root ${OUTPUT_ROOT}/probe_repo_features/v2_fair \
    --out-root ${OUTPUT_ROOT}/probe_repo_results/v2_fair --log ${OUTPUT_ROOT}/probe_repo_results/v2_fair/readout_log.txt
python scripts/v2_fair/e_r_run_readout.py --tasks abo   --models <...> --union data/manifests/material_invalid_union_v2.json \
    --features-root ${OUTPUT_ROOT}/probe_repo_features/v2_fair --out-root ${OUTPUT_ROOT}/probe_repo_results/v2_fair
python scripts/v2_fair/e_r_run_readout.py --tasks paco  --models <...> --union data/manifests/material_invalid_union_v2.json \
    --features-root ${OUTPUT_ROOT}/probe_repo_features/v2_fair --out-root ${OUTPUT_ROOT}/probe_repo_results/v2_fair
# >=4 hard-patch sensitivity
python scripts/v2_fair/e_r_run_readout.py --tasks abo,paco --models <...> --union data/manifests/material_invalid_union_v2_valid4.json \
    --min-hard 4 --final-readouts R3 --out-root ${OUTPUT_ROOT}/probe_repo_results/v2_fair/valid4
```


### 1b. WoW-1 and Cosmos-Predict2.5 (post-trained), single frame
```bash
source ${PROBE_REPO}/scripts/v2_fair_drivers/generative/env_generative.sh
CUDA_VISIBLE_DEVICES=0 bash ${PROBE_REPO}/scripts/v2_fair_drivers/generative/sf_chain.sh wow_1p3b      # env wow_probe for extraction
CUDA_VISIBLE_DEVICES=1 bash ${PROBE_REPO}/scripts/v2_fair_drivers/generative/sf_chain.sh cosmos25_2b   # env cosmos_probe for extraction
```
(smoke -> 00_extract of the 3 tasks -> store checks -> mass / ABO / PACO / >=4-sensitivity readouts through `run_frozen.py`; outputs in
`${OUTPUT_ROOT}/generative_sf/work/results/v2_fair`.)

### 1c. MiniMax-H3 (mass)
Extraction: `python ${PROBE_REPO}/scripts/v2_fair/00_extract.py --model minimax_h3 --task mass136 ...` (env `diffusion_encoder`;
adapter `src/mass_probe/v2_fair/models/minimax_h3.py`, core `scripts/h3_ltx25/h3/h3_core.py`). Readout:
`python <run_frozen.py> ${PROBE_REPO}/scripts/v2_fair/e_r_run_readout.py --tasks mass --models ltx25_22b,minimax_h3 --out-root
${OUTPUT_ROOT}/h3_ltx25/results_v2_fair`. The original wrapper `run_frozen.py` of that run is not in this release; it performs the same
canonical-table patch as `probe_repo/scripts/v2_fair_drivers/generative/run_frozen.py`. The exact extraction command line was not
recovered.

### 1d. Video Depth Anything-B (single image)
```bash
conda activate diffusion_encoder; export PYTHONPATH=${PROBE_REPO}/src:${PROBE_REPO}/vda   # VDA_REPO = official repo @ 4f5ae23
python ${PROBE_REPO}/scripts/v2_fair/00_extract.py --model gs_vda_v2f:vda_b --task mass136 abo_material paco_material \
    --out-root ${OUTPUT_ROOT}/features_gs/R1/v2_fair --device cuda:0 --num-workers 4
for t in mass abo paco; do  # material tasks add --union ${PROBE_REPO}/data/manifests/material_invalid_union_v2.json
  python ${PROBE_REPO}/vda/run_frozen.py ${PROBE_REPO}/scripts/v2_fair/e_r_run_readout.py --models vda_b --tasks $t \
      --features-root ${OUTPUT_ROOT}/features_gs/R1/v2_fair --out-root ${OUTPUT_ROOT}/release_geometry_seg/runs/R1/out/results/v2_fair
done
```

### 1e. V-JEPA 2.1 B/L/g/G, VideoMAEv2-g, VideoPrism-L, Qwen3-VL-8B vision tower (single image), plus DINOv3-L reference
```bash
B=${VPLS_CODE}/single_image_video_encoders/bin
# extraction (env per model): vjepa21_vitb/vitl/vitg/vitG, videomaev2_g, qwen3vl_8b_vis -> vjepa_probe; videoprism_l -> videoprism_jax
bash $B/v2f_extract.sh vjepa_probe venc_v2f:vjepa21_vitl mass136          # likewise abo_material, paco_material
EXTRA_PYTHONPATH=${PYOVERLAY_VP} XLA_PYTHON_CLIENT_MEM_FRACTION=0.12 bash $B/v2f_extract.sh videoprism_jax venc_v2f:videoprism_l mass136
bash $B/v2f_extract.sh diffusion_encoder dinov3_vitl16 'mass136 abo_material paco_material'
# frozen v2_fair readouts -> ${OUTPUT_ROOT}/baseline_runs/results/single_image_v2f
bash $B/v2f_readout.sh mass <model>
bash $B/v2f_readout.sh abo,paco <model>
# readout heads re-fitted and saved (same numbers), per item
bash $B/heads_frozen.sh video_encoders_single_image mass vjepa21_vitl,qwen3vl_8b_vis,videomaev2_g,videoprism_l,vjepa21_vitb,vjepa21_vitg,vjepa21_vitG,dinov3_vitl16
bash $B/heads_frozen.sh video_encoders_single_image abo  <same list>
bash $B/heads_frozen.sh video_encoders_single_image paco <same list>
# bootstrap CIs and summary tables
python $B/t1_ci.py            # -> results/bootstrap_ci/table1_ci.csv
python $B/summarize_single_image.py
```

## 2. Table 20 (last layer, linear vs MLP) and single-image MLP heads

```bash
B=${VPLS_CODE}/single_image_video_encoders/bin
# ABO mass MLP head on the ridge-selected key, 10 fold shards (seeds 0,1,2; grid h{256,1024} x dropout{0,0.3} x wd{1e-4,1e-2})
for i in 0 1 2 3 4 5 6 7 8 9; do bash $B/mass_mlp.sh <model> $i/10; done           # dinov3_vitl16 used --key L24
# models: vjepa21_vitb vjepa21_vitl vjepa21_vitg vjepa21_vitG videomaev2_g videoprism_l qwen3vl_8b_vis dinov3_vitl16 ltx25_22b vggt_1b cosmos25_2b
python $B/mass_mlp_heads.py --model <model> --item video_encoders_single_image     # save the selected MLP heads
# material MLP head (seeds 0,1,2) on the candidate keys
bash $B/material_mlp.sh <model> abo  <keys>      # e.g. vjepa21_vitl abo L06,L12,L18,L24
bash $B/material_mlp.sh <model> paco <keys>
python $B/heads_material_mlp.py
```
Keys used: vjepa21_vitb L03,L06,L09,L12; vjepa21_vitl / dinov3_vitl16 L06,L12,L18,L24; vjepa21_vitg / videomaev2_g L10,L20,L30,L40;
vjepa21_vitG L12,L24,L36,L48; videoprism_l L07,L14,L21,L28; qwen3vl_8b_vis L07,L14,L21,L27; ltx25_22b L29_s0.420; cosmos25_2b abo
L14_s0.420 / paco L21_s0.255; vggt_1b abo L6 / paco enc.
Genesis mean-speed and friction cells of Table 20 come from section 3b.

## 3. Table 20 / Figure 2 / Figure 3: layer-wise probes

### 3a. ABO mass and PACO material, every layer (DINOv3-L, V-JEPA 2.1-L, Qwen3-VL-8B, VGGT, Cosmos-Predict2.5, LTX-2.5)
```bash
B=${VPLS_CODE}/layerwise/image_properties/bin       # outputs under ${OUTPUT_ROOT}/paper_runs_20261106_layerwise
bash $B/lw_extract.sh <model> mass136                                   # env chosen inside (see script)
bash $B/lw_extract.sh <model> paco_material --part i/n                  # n = 1, 2 or 4 depending on model size
bash $B/lw_readout.sh mass <model>                                      # ridge, all layers
bash $B/lw_readout.sh paco <model>                                      # LDA R3 -> R0/R1/R3, all layers
bash $B/mass_mlp.sh <model> <comma-separated layer keys> --folds in_domain   # mass MLP, all layers (seeds 0,1,2)
bash $B/mass_loco_best.sh <model>                                       # best in-domain layer -> all folds (held-out categories)
bash $B/material_mlp.sh <model> <comma-separated layer keys>            # PACO material MLP, all layers (seeds 0,1,2)
conda activate diffusion_encoder
python $B/anchor_check.py mass <model>; python $B/anchor_check.py paco <model>
python $B/heads_check.py mass <model>;  python $B/heads_check.py paco <model>
python $B/summarize_layerwise.py; python $B/final_tables.py             # run by hand (command reconstructed)
```
Layer keys per model are listed in `layerwise/image_properties/keys.txt` (LTX-2.5 uses sigma 0.420 keys `Lxx_s0.420`, Cosmos uses
`Lxx_s0.255`, VGGT uses `enc,L1..L7`).

### 3b. Genesis friction scenes: mean speed and friction coefficient, every layer (+ DINOv3 S/B/L/H+/7B and V-JEPA 2.1 B/L/g/G scale)
```bash
X=${VPLS_CODE}/layerwise/genesis_friction; MW=$X/tasks/memwatch.sh
# image encoders, per frame, all blocks (dinov3_vits16/vitb16/vitl16/vith16plus/vit7b16, vggt_1b)
conda activate diffusion_encoder; cd $X/extract; $MW <model>-s0of1 python -I extract_ei2_T.py --model <model> --shard 0/1
# video encoders (vjepa21_vitb/vitl/vitg/vitG, qwen3vl_8b_vis) with the Genesis-area extractor
conda activate vjepa_probe; cd ${GENESIS_CODE}/video_encoder_pipeline/exp_genesis/extract
python -B extract_genesis.py --ckpt <ckpt> --dataset main --tasks friction --modes ordered --shard 0/1 \
    --out-root ${OUTPUT_ROOT}/paper_runs_20261106_layerwise/features/genesis_friction
conda activate cosmos_probe; cd $X/extract; python -I extract_cosmos_T.py --model cosmos25_2b --group e0 --modes ordered --sigmas t671 --shard 0/1
conda activate ltx25_probe;  cd $X/extract; python run_ltx_genesis_T.py --group e0 --modes ordered --sigma selected --shard 0/1
# readouts: ridge + MLP per layer, 3 seeds, then assemble; finally the summary
conda activate diffusion_encoder; cd $X/readout
for s in 91801 91802 91803; do python -I friction_lw.py --model <model> --stage compute --seeds $s; done
python -I friction_lw.py --model <model> --stage assemble
python -I summary_friction.py
```
`friction_lw.py` imports the Genesis readout core from `${GENESIS_CODE}/rerun_pipeline/readout` (published by the Genesis area).

## 4. Figure 4 / Figure 11: model scale

### 4a. DINOv3 S/B/L/H+/7B, ABO mass (ridge and MLP, every layer)
```bash
B=${VPLS_CODE}/dinov3_scale/bin                       # outputs under ${OUTPUT_ROOT}/temporal_and_shape_controls/R/res/abo_mass
for m in dinov3_vits16 dinov3_vitb16 dinov3_vith16plus dinov3_vit7b16; do
  bash $B/lw_extract.sh $m mass136
  bash $B/lw_readout.sh mass $m
  conda activate diffusion_encoder; python $B/anchor_check.py $m
  bash $B/mass_mlp.sh $m <8 layer keys per group, 5 for 7B> --folds in_domain     # all layers, seeds 0,1,2
  bash $B/mass_loco_best.sh $m
  python $B/heads_check.py mass $m
done
# DINOv3-L: anchor only (main numbers reused from section 3a): lw_extract, lw_readout, mass_mlp.sh dinov3_vitl16 L21 --folds in_domain, anchor_check
cd ${VPLS_CODE}/dinov3_scale && python dscale_summary.py      # -> temporal_and_shape_controls/results/dinov3_scale_abo_mass
```
The task list (dependencies, GPU memory) is generated by `python ${VPLS_CODE}/dinov3_scale/mk_dino_tasks.py [--dry]`.

### 4b. Genesis scale: section 3b with the DINOv3 and V-JEPA 2.1 size series.

### 4c. V-JEPA 2.1 B/L/g/G single-image readouts: section 1e / 2.

### 4d. DINOv3 S/B/L/H+/7B PACO material MLP (last layer)
```bash
source ${VPLS_CODE}/material_mlp_lastlayer/env.sh     # env diffusion_encoder; features -> ${OUTPUT_ROOT}/release_image_encoders/material_mlp
bash ${VPLS_CODE}/material_mlp_lastlayer/chain.sh     # last-layer ABO+PACO extraction lanes + MLP workers (m2_mlp.py), seeds 0,1,2
python ${VPLS_CODE}/material_mlp_lastlayer/m1_verify.py --model <model>   # store check per model
python ${VPLS_CODE}/material_mlp_lastlayer/m2_summarize.py           # -> summary/material_lastlayer_mlp.csv
```
Single model: `bash ${VPLS_CODE}/material_mlp_lastlayer/extract_one.sh <model>`, then MLP workers `cd ${VPLS_CODE}/material_mlp_lastlayer && python m2_mlp.py worker --wid <i>` (they pick up all pending model x dataset x split units; `python m2_mlp.py units --model <model> --ds paco --split <split>` runs one unit).

## 5. Queue runner
The original runs used a file-based GPU queue (`single_image_video_encoders/runner.py`, `layerwise/image_properties/runner.py`;
task files created with `bin/mktask.sh`); every task file contained exactly one of the commands above plus `# GPU_MEM_GB` /
`# HOST_MEM_GB` headers. The runner is optional; commands can be run directly.
