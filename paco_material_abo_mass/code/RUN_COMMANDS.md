# Run commands of the full-PACO supplementary run

The run was executed as a dependency queue of 101 bash tasks (all in `tasks/`, the exact final versions that completed). Each
task declares its resources and dependencies in its header:
```
# GPUS: 1          (0 = CPU task; 1 or 2 cards)
# WHERE: any|batch (batch = needs the multi-card batch job, e.g. > 150 GB host memory)
# MEM_GB: 40       (host-memory estimate used by the runner)
# AFTER: name1,name2   (task names = file name without the 2-digit priority prefix and .sh)
```
Lower priority prefixes run first. Original hardware: H100 80 GB cards; one 4-card and one 2-card batch job plus one interactive
card, sharing the queue directory `$OUTPUT_ROOT/queue`.

## Conda environments
| Environment | Used for |
|---|---|
| `vjepa_probe` | VideoMAEv2 ViT-g feature extraction (PyTorch, bf16) |
| `videoprism_jax` | VideoPrism Large feature extraction (JAX). pandas/pyarrow/dateutil were added from another environment through `PYOVERLAY_VP` (a directory of site-packages links, appended to `PYTHONPATH`) |
| `ltx25_probe` | LTX-2.5 feature extraction (video branch, bf16) |
| `v2f_diffusion` | MiniMax-H3 feature extraction (torch 2.6.0+cu124, diffusers 0.40.0) |
| `diffusion_encoder` | all read-outs (cosine / logistic / PCA+LDA / ridge, GPU fp64), material and mass MLPs, checks, summaries, tables |
| system `python3` | queue runner (`queue/runner.py`, standard library only) |
Exact package versions of these environments are listed in the main package (`env/`).

## 0. Setup

For ABO mass, first follow [the ABO input guide](../../ABO_DATA.md) from the repository root. `python tools/prepare_abo.py --task mass --archive-dir /path/to/abo-zips` installs the saved images, masks, and frozen mass manifest. Set `DATA_ROOT` to that installation root, which contains `data/ABO_derived/`; the same root must also contain the PACO inputs for PACO tasks. Obtain PACO media separately. Then enter `paco_material_abo_mass/` for the commands below.

Sourcing `code/env.sh` sets `MATERIAL_MASK_DIR` to the released ABO/PACO masks under `code/visual_properties_layers_scale/probe_repo/data/manifests/` in the repository root. All models use its main mask for the paper comparison and its `valid4` mask for the four-hard-patch sensitivity analysis.
```bash
export DATA_ROOT=/path/to/data          # data/PACO/{images,masks,annotations}, data/ABO_derived/mass136_dataset, cache/venc_weights (video-encoder checkpoints)
export MODEL_ROOT=/path/to/hf_cache     # hub/models--Lightricks--LTX-2.5, hub/models--MiniMaxAI--MiniMax-H3, ...
export OUTPUT_ROOT=/path/to/run_dir     # features/, results/, logs/, queue/ will be created here
source code/env.sh                      # sets SUPP_CODE, PROBE_REPO (= code/shared), CANON_ROOT (= manifests/canon), HF_HOME, MASS_PROBE_ROOT
mkdir -p $OUTPUT_ROOT/{queue/{pending,running,done,failed},logs,locks,results,features,h3/canon,h3/cover,h3/ref_lists}
# inputs that the original run prepared by hand before queueing:
cp manifests/canon/features/material_pair/paco/vitl16/index.parquet $OUTPUT_ROOT/h3/canon/paco_vitl16_index.parquet
cp -r manifests/paco_common/reference_lists_main         $OUTPUT_ROOT/h3/ref_lists/paco
cp -r manifests/paco_common/reference_lists_sensitivity_min4 $OUTPUT_ROOT/h3/ref_lists/paco_valid4
# MiniMax-H3 coverage table (masks only, CPU); the released copy is manifests/minimax_h3/coverage/paco_h3_cover_info.parquet
conda activate diffusion_encoder
python $SUPP_CODE/minimax_h3/bin/cover_info.py --out $OUTPUT_ROOT/h3/cover/paco_h3_cover_info.parquet --side 512 --grid 16
# optional CPU pre-checks of the coverage on each model grid (released copies in manifests/<model>/coverage/)
python $SUPP_CODE/videoenc/coverage_precheck.py --side 448 --grid 32 --out $OUTPUT_ROOT/videoenc/checks/cover_videomaev2_g_448.parquet
python $SUPP_CODE/videoenc/coverage_precheck.py --side 576 --grid 32 --out $OUTPUT_ROOT/videoenc/checks/cover_videoprism_l_576.parquet
python $SUPP_CODE/ltx/coverage_precheck.py      # LTX-2.5 grids (PACO 512/16x16, ABO 256/8x8)
```
The reference lists of DINOv3 ViT-L/16 / MAE ViT-L/16 were produced with `minimax_h3/bin/lists_ref.py` from those models' result
files (main package); the released copies are used above.

## 1. Queue mode (as in the original run)
```bash
cp code/tasks/*.sh $OUTPUT_ROOT/queue/pending/ && touch $OUTPUT_ROOT/queue/HOLD   # HOLD keeps runners alive while the queue is empty
sbatch code/queue/runner.slurm     # 4-card runner (runs WHERE: any and WHERE: batch tasks)
sbatch code/queue/runner2.slurm    # optional 2-card runner sharing the same queue
bash   code/queue/run_local.sh     # optional single-card runner on an interactive node (WHERE: any, GPUS <= 1)
bash   code/queue/qstat.sh         # queue status
rm $OUTPUT_ROOT/queue/HOLD         # runners exit once pending/ and running/ are empty
```
The runner claims tasks by atomic `mv` into `running/`, sets `CUDA_VISIBLE_DEVICES` and thread counts, moves finished tasks to
`done/` (exit 0) or `failed/`, propagates failures to dependants, and warns (`queue/STALL_ALERT`) if ready tasks wait > 20 min.

## 2. Direct mode: the same tasks in dependency order
Every task can also be run by hand (`bash code/tasks/<task>.sh` with `CUDA_VISIBLE_DEVICES` set). Order per model:

**VideoMAEv2 ViT-g** (same for VideoPrism Large with `videoprism_l`, candidate layers L07,L14,L21,L28, last layer L28):
1. `10_videomaev2_g_extract` - `videoenc/run_extract.sh videomaev2_g $OUTPUT_ROOT/features/videomaev2_g`: frozen `scripts/v2_fair/00_extract.py`
   via `videoenc/extract_fb.py --fallback max_cover --model venc_all_v2f:videomaev2_g --task paco_material` (all blocks; one forward
   pass stores both the original pooling and the fallback pooling), then `videoenc/split_dual.py --cand L10,L20,L30,L40` splits it into
   `orig4` (original rule, 4 candidate layers), `fbmax4`, `fbmaxlast`, `fbmax_all` (fallback rule).
   Single image = 16-frame static clip, 8 temporal tokens averaged, input side 448 (VideoPrism: T=1, side 576); bf16.
2. `20_videomaev2_g_repro` - old-subset reproduction on `orig4` (`videoenc/run_readout.sh`, `videoenc/run_mlp.sh`, `videoenc/repro_check.py`).
3. `30_..._full_readout` (unified evaluation on `fbmax4` + `videoenc/dataset_check.py`), `31_..._mlp_c0..c3` (MLP on all layers x 6
   splits, `videoenc/material_mlp/m2_mlp.py units`), `32_..._lastlayer`, `33_..._layerwise_readout`, `34_..._valid4` (`--min-hard 4`, original rule),
   `35_..._mlp_rerun_check`.
4. `40_..._finalize` (`videoenc/finalize.sh videomaev2_g L10,L20,L30,L40 L40 40`: summaries, bootstrap CI, heads archive, automatic acceptance),
   `90_..._delete_features`, `95_videoenc_ranking` (`videoenc/ranking.py`, supplementary ranking tables).

**LTX-2.5** (all tasks `source $SUPP_CODE/ltx/env.sh`, which defines `extract`, `readout`, `mkview`):
1. `10_ltx25_ext_all_mass` (`extract ltxfb_v2f:all_nofb mass136 $FEAT/all --part i/2`) and `10_ltx25_ext_all_paco_p{0..7}of8`
   (`extract ltxfb_v2f:all paco_material $FEAT/all --part i/8`): frozen `00_extract.py`, all 48 blocks, noise levels 0/0.150/0.255/0.420
   (+0.671 for mass), noise seeds 1000-1003, empty text prompt, single frame, input 512 (PACO) / 256 (ABO), bf16; the PACO spec
   enables the max-cover fallback (`ltx/ltxfb_v2f.py`).
2. Unified evaluation: `20_ltx25_ro_v2f_mass`, `20_ltx25_ro_v2f_paco_full` (fallback on, `LTX_ZERO_HARD_FALLBACK=max_cover`),
   `20_ltx25_ro_v2f_paco_repro` (fallback off, old subset), `20_ltx25_ro_v2f_paco_valid4`; frozen `e_r_run_readout.py` through
   `ltx/run_frozen_fb.py` on symlink views of the candidate keys.
3. MLPs: `21_ltx25_mlp_v1mass_s{0..9}of10` + `22_ltx25_mlp_v1mass_heads` (mass MLP, 10 fold shards, `ltx/mass_mlp_v2f.py`, `ltx/mass_mlp_heads.py`),
   `21_ltx25_mlp_v2f_paco_{full,repro}` (material MLP on the selected key, `ltx/material_mlp/run_m2.py units`).
4. Layer-wise: `21_ltx25_ro_lw_mass_ridge`, `21_ltx25_mlp_lw_mass_id_g{0..5}`, `21_ltx25_mlp_lw_mass_anchor_full`, `22_ltx25_mlp_lw_mass_loco_best`,
   `23_ltx25_cmp_lw_mass_mlp` (`ltx/lw/mass_mlp_lw.py`, `ltx/lw/mass_select_best.py`); `21_ltx25_ro_lw_paco_repro`, `22_ltx25_mlp_lw_paco_repro`,
   `23_ltx25_ro_lw_paco_full`, `24_ltx25_mlp_lw_paco_full_g{0..11}`, `25_ltx25_cmp_lw_paco_mlp_full` (48 layers at the selected noise level 0.420).
5. `40_ltx25_check_all` (`ltx/check_all.py`: comparisons, CIs, summary), `41_ltx25_supp_tables` (`ltx/supp_tables.py`), `90_ltx25_clean_features`.

**MiniMax-H3** (all tasks `source $SUPP_CODE/minimax_h3/bin/_task_hdr.inc`):
1. `10_minimax_h3_extract_w{0..3}` - `minimax_h3/bin/run_b1_fb.py --fallback max_cover --task paco_material --parts 16 --worker i/4`
   (runs `scripts/h3_ltx25/h3/run_b1.py` = `00_extract.run_task`): layers 10/20/30/40/50 x noise 0/0.150/0.255/0.420 (4 fixed noise seeds
   averaged per level), single key frame, empty text, input 512, batch 8.
   `11_minimax_h3_extract_lw_w{0..3}` - the remaining 45 layers (`--model h3lw:minimax_h3 --positions ...`) into a separate store.
2. `20_minimax_h3_merge_check` (`link_store.py`, `check_store.py`: one merged 200-key view), `30_minimax_h3_readout_old_subset`
   (original rule, old instance list, `compare_old.py`; also produces the ">= 4 hard cells" sensitivity table),
   `40_minimax_h3_readout_full` (`readout_wrap.py --valid-from <coverage> --valid-col valid_fallback` + frozen `e_r_run_readout.py`; `lists_check.py`; `summarize.py`),
   `41_minimax_h3_layerwise_lda_lastlayer`, `45_minimax_h3_mlp_g{0..4}` (`minimax_h3/mlp/m2_mlp.py units`, 10 layers each x 6 splits, `H3_FALLBACK_VALID=1`),
   `60_minimax_h3_summary` (`methods_summary.py`), `90_minimax_h3_accept_cleanup` (`accept_auto.py`, then feature deletion).

## 3. Read-out settings (identical to DINOv3 ViT-L/16 and MAE ViT-L/16)
* Material, linear: cosine (no training); logistic regression on [|a-b|, a*b] with C in {0.01, 0.1, 1, 10} chosen on validation balanced
  accuracy; PCA-whitened 64-d + LDA + cosine (torch fp64). Thresholds chosen on validation. Layer (and noise level) selection: mean
  LDA validation balanced accuracy over the held-out folds f0-f3, ties -> seen-material validation -> lower noise -> candidate order.
* Material, MLP: 2-layer projection head (supervised contrastive), grid h {256, 1024} x dropout {0, 0.3} x weight decay {1e-4, 1e-2},
  seeds {0, 1, 2}; combination chosen on validation AUROC, threshold on validation; `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
* Mass: ridge on standardised features (exact GPU fp64 solution), alpha in 1e-6...1e6 on validation MAE (ties -> larger alpha);
  random split + 49 leave-one-category-out folds; MLP: 2 hidden layers, L1 loss, 3 seeds averaged, 10 fold-shard ensemble.

## 4. Replay after regenerating predictions

The CPU script below reads `predictions/` in the original full-PACO experiment layout. Extract features and generate these predictions first. Use the [artifact guide](../../ARTIFACTS.md) to identify the required model-specific readout archives.
```bash
python replay/replay_level1.py                       # CPU, minutes: recompute all reported numbers from predictions/
SUPP_ROOT=$PWD sbatch replay/replay_level3_videomae.sh   # GPU, ~10 min: re-extract 12 images and re-score with released heads
```
