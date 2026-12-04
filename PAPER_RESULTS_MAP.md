# Paper results map

`PAPER_RESULTS_MAP.csv` links every printed number of the final paper (tables, plotted values, and numbers quoted in the text)
to the run that produced it, the model configuration, the data split, the readout, the recorded output paths,
and the code entry point. To rerun a cell, first match its paper item, target and model. Use the [experiment index](README.md#experiment-index)
for the executable workflow and [package selector](ARTIFACTS.md) for its inputs. The prediction paths document the original runs' output layout and serve as reference paths for locally generated results.
The [file manifest](RELEASE_MANIFEST.csv) lists the files distributed in the current artifact release.
Full per-sample predictions and generated result folders are produced by running the experiments; they are not distributed as precomputed downloads.
Generate the required outputs before using a replay script, and configure their paths and schemas to match that script.
The CPU observation-control example has its own bundled inputs under `examples/data/observation_controls/`.

Item numbers follow the compiled paper: Tables 1-23 and Figures 1-11 are numbered continuously through the appendix.

## Columns of `PAPER_RESULTS_MAP.csv`

| Column | Meaning |
|---|---|
| `paper_item` | printed table / figure number, or `Text: <section>` for numbers quoted in the text |
| `tex_file` | TeX file of the item in the paper source |
| `cell_scope` | the cells covered by the row (row / column / model / metric / condition); cells with the same source may share a row |
| `paper_value` | value(s) as printed (for figures: plotted value, read from the vector PDF where no number is printed) |
| `reproduced_value` | value recorded during the original experiment-to-paper checks, using the original run outputs |
| `match` | `exact` (identical at printed precision), `rounding` (differs only by rounding of an unrounded value, or the text rounds / brackets a table value), `mismatch` (the printed value comes from a different run than the recorded comparison source; explained in the notes and below), `untraced` (no source found), `n/a` (no numeric content) |
| `source_run_dir` | name of the original run directory (relative; some names are kept in their original, partly non-English form) |
| `model_config` | backbone, layer / block, noise level, input and pooling of the features |
| `data_split` | dataset, split and number of test items |
| `readout` | readout type and its selection rule |
| `readout_path`, `prediction_path`, `code_entry` | reference paths relative to the repository/artifact root; prediction paths describe generated outputs, and actual distributed files are listed in `RELEASE_MANIFEST.csv`. `{a,b}` and `{0..4}` are brace expansions, `<seed>` / `<model>` stand for a set of files; text in parentheses after a path gives the filter (columns / values) for the relevant rows |
| `notes` | provenance details, protocol notes and caveats |
| `area` | the part of the release that documents the item (code under `code/<area>/`, readouts under `readouts/<area>/`, ...) |

The map preserves the original output paths, including brace expansions and placeholders. These paths describe the
run layout; they are not an inventory of downloadable files. Full-PACO supplementary rows use paths under
`paco_material_abo_mass/`. The `reproduced_value` and `match` columns preserve the historical checking records.
Their values describe the original comparison, not a fresh replay of the current public package.

## Summary

These counts summarise the original experiment-to-paper checks. They do not indicate which generated outputs are included in the release.

Total rows: 2574 (exact 2059, rounding 511, mismatch 2, untraced 0, not applicable 2).

| Paper item | Rows | exact | rounding | mismatch | untraced |
|---|---|---|---|---|---|
| Figure 1 | 1 | 0 | 0 | 0 | 0 |
| Table 1 | 1 | 0 | 0 | 0 | 0 |
| Table 2 | 180 | 22 | 158 | 0 | 0 |
| Table 3 | 12 | 12 | 0 | 0 | 0 |
| Table 4 | 37 | 14 | 23 | 0 | 0 |
| Table 5 | 18 | 18 | 0 | 0 | 0 |
| Figure 2 | 29 | 0 | 28 | 1 | 0 |
| Figure 3 | 32 | 31 | 0 | 1 | 0 |
| Figure 4 | 36 | 0 | 36 | 0 | 0 |
| Figure 5 | 180 | 177 | 3 | 0 | 0 |
| Figure 6(a) | 1 | 1 | 0 | 0 | 0 |
| Figure 6(b) | 1 | 1 | 0 | 0 | 0 |
| Figure 6(c) | 4 | 4 | 0 | 0 | 0 |
| Table 6 | 19 | 19 | 0 | 0 | 0 |
| Table 7 | 22 | 22 | 0 | 0 | 0 |
| Table 8 | 11 | 11 | 0 | 0 | 0 |
| Table 9 | 7 | 7 | 0 | 0 | 0 |
| Table 10 | 39 | 12 | 27 | 0 | 0 |
| Table 11 | 72 | 17 | 55 | 0 | 0 |
| Table 12 | 22 | 6 | 16 | 0 | 0 |
| Table 13 | 22 | 7 | 15 | 0 | 0 |
| Table 14 | 10 | 10 | 0 | 0 | 0 |
| Table 15 | 6 | 6 | 0 | 0 | 0 |
| Table 16 | 7 | 7 | 0 | 0 | 0 |
| Table 17 | 22 | 6 | 16 | 0 | 0 |
| Table 18 | 6 | 6 | 0 | 0 | 0 |
| Figure 7 | 1 | 1 | 0 | 0 | 0 |
| Figure 8 | 1 | 1 | 0 | 0 | 0 |
| Figure 9 | 1 | 1 | 0 | 0 | 0 |
| Figure 10 | 1 | 1 | 0 | 0 | 0 |
| Table 19 | 648 | 648 | 0 | 0 | 0 |
| Table 20 | 48 | 0 | 48 | 0 | 0 |
| Figure 11 | 72 | 0 | 72 | 0 | 0 |
| Table 21 | 810 | 810 | 0 | 0 | 0 |
| Table 22 | 100 | 100 | 0 | 0 | 0 |
| Table 23 | 15 | 15 | 0 | 0 | 0 |
| Text: Section 4 | 16 | 11 | 5 | 0 | 0 |
| Text: Section 4 (Mass and Material from Vision) | 1 | 0 | 1 | 0 | 0 |
| Text: Section 4 (Material from Touch and Sound) | 6 | 2 | 4 | 0 | 0 |
| Text: Section 4 (Physical Consistency and Interaction) | 3 | 3 | 0 | 0 | 0 |
| Text: Section 4 (Physical States and Dynamical Factors) | 1 | 1 | 0 | 0 | 0 |
| Text: Section 4 (Probing techniques) | 1 | 0 | 1 | 0 | 0 |
| Text: Section 4 (Temporal Cues) | 4 | 4 | 0 | 0 | 0 |
| Text: Section 4 (Viewpoint, shape, and object identity) | 4 | 4 | 0 | 0 | 0 |
| Text: Appendix (Feature-Space Visualizations) | 6 | 6 | 0 | 0 | 0 |
| Text: Appendix (Physion++ mass) | 3 | 3 | 0 | 0 | 0 |
| Text: Appendix (Physion++ speed) | 2 | 2 | 0 | 0 | 0 |
| Text: Appendix (depth context and calibration) | 9 | 9 | 0 | 0 | 0 |
| Text: Appendix C | 1 | 1 | 0 | 0 | 0 |
| Text: Appendix C (Friction Trajectories) | 1 | 1 | 0 | 0 | 0 |
| Text: Appendix C (Scenarios and Grouped Splits) | 1 | 1 | 0 | 0 | 0 |
| Text: Appendix E | 1 | 1 | 0 | 0 | 0 |
| Text: Appendix E (Synthetic Materials) | 2 | 2 | 0 | 0 | 0 |
| Text: Appendix E (Temporal Transformations) | 1 | 1 | 0 | 0 | 0 |
| Text: Appendix E (Viewpoint and Shape Transfer) | 1 | 1 | 0 | 0 | 0 |
| Text: Appendix F | 11 | 9 | 2 | 0 | 0 |
| Text: Appendix F.2 (direction paragraph) | 1 | 0 | 1 | 0 | 0 |
| Text: Appendix Observation Controls (Temporal Cues) | 2 | 2 | 0 | 0 | 0 |
| Text: Appendix Observation Controls (Viewpoint and Shape) | 2 | 2 | 0 | 0 | 0 |

## Sources by paper item

### Figure 1

- TeX source: `sections/1_intro.tex`; rows: 1 (n/a 1).
- Concept schematic without data.

### Table 1

- TeX source: `tables/table_3.2.tex`; rows: 1 (n/a 1).
- Descriptive overview of datasets, tasks and metrics; dataset sizes and splits are documented in `manifests/` and in the per-area `code/<area>/RUN_COMMANDS.md`.

### Table 2

- TeX source: `tables/table_visual_properties.tex`; rows: 180 (rounding 158, exact 22).
- Mass: single-image ridge on ABO (random split and category held-out, log2-mass MAE); material: PCA-whitened LDA on PACO (seen-material and material held-out pairs, balanced accuracy). Retained and rank columns are computed from the displayed three-decimal scores.
- The material columns of VideoPrism Large, VideoMAEv2 ViT-g, MiniMax-H3 and LTX-2.5, and the mass columns of LTX-2.5, come from the full-PACO supplementary run (`paco_material_abo_mass/`, 40,561 PACO instances).
- Layer selection: the LTX-2.5 row uses candidate-layer values; the other layer-wise models use all-layer validation-selected values (see "Known discrepancies").
- Original run directories: `dinov3/probe_repo/results/v2_fair/mass136/sam3`; `paper_runs_20261112_full_paco/results/paco_full_videoprism_l`; `paper_runs_20261112_full_paco/results/paco_full_videomaev2_g`; `paper_runs_20261112_full_paco/results/minimax_h3_paco/full_fallback/results`; `paper_runs_20261112_full_paco/results/ltx25_22b/v2f_paco_full`; `paper_runs_20261112_full_paco/results/ltx25_22b/v2f_mass`; `paper_runs_20261106_layerwise/results/abo_mass/dinov3_vitl16`; `paper_runs_20261106_layerwise/results/paco_material/dinov3_vitl16`; and 24 more
- Model configurations: sam3 L24; VideoPrism Large (JAX, bf16), single image T=1, input 576 (32x32 cells); VideoMAEv2 ViT-g (bf16), single image as 16-frame static clip, input 448 (32x32 cells); MiniMax-H3 (bf16), single key frame, input 512 (16x16 cells), empty text; LTX-2.5 22B video branch (bf16), single frame, input 512 (16x16 cells), empty text, noise seeds 1000-1003; LTX-2.5 22B video branch, single frame, input 256 (8x8 cells), coverage-weighted mask pooling; dinov3_vitl16 L24; dinov3_vitl16; sam3; qwen3vl_8b_vis L25; and 22 more
- Data splits: derived from displayed scores; ABO mass random split test (216 images); ABO leave-one-category-out, 49 categories pooled (2045 images); PACO seen-material test pairs (13,893); PACO material hold-out folds 0-2, unseen-unseen pairs (3,889/3,900/3,869), mean of folds; and 4 more
- Readouts: ridge; LDA (R3); PCA-whitened 64-d + LDA + cosine, threshold on validation (split S1, readout R3); PCA-whitened 64-d + LDA + cosine, threshold on validation (splits S2_f0-f2, test_kind unseen_unseen, readout R3); and 6 more
- Readout files: `readouts/visual_properties_layers_scale/single_image/sam3/`; `readouts/visual_properties_layers_scale/layerwise/dinov3_vitl16/`; `readouts/visual_properties_layers_scale/layerwise/qwen3vl_8b_vis/`; `readouts/visual_properties_layers_scale/single_image/siglip2_base_512/`; `readouts/visual_properties_layers_scale/layerwise/vggt_1b/`; `readouts/visual_properties_layers_scale/layerwise/vjepa21_vitl/`; and 14 more
- Prediction output reference paths: `predictions/visual_properties_layers_scale/single_image/sam3/`; `predictions/visual_properties_layers_scale/layerwise/dinov3_vitl16/`; `predictions/visual_properties_layers_scale/layerwise/qwen3vl_8b_vis/`; `predictions/visual_properties_layers_scale/single_image/siglip2_base_512/`; `predictions/visual_properties_layers_scale/layerwise/vggt_1b/`; `predictions/visual_properties_layers_scale/layerwise/vjepa21_vitl/`; and 14 more
- Code: `code/visual_properties_layers_scale/probe_repo/scripts/`; `code/visual_properties_layers_scale/layerwise/image_properties/`; `code/visual_properties_layers_scale/single_image_video_encoders/`; `paco_material_abo_mass/replay/replay_level1.py`; `paco_material_abo_mass/code/tasks/20_ltx25_ro_v2f_mass.sh`; `paco_material_abo_mass/code/tasks/30_videoprism_l_full_readout.sh`; and 3 more

### Table 3

- TeX source: `tables/table_dynamics.tex`; rows: 12 (exact 12).
- Genesis physical states and dynamical parameters, test R2 over three grouped partitions; ranks are averaged within the two target groups.
- Original run directories: `derived from the Table 3 values`; `dinov3/[first-round output]/results/genesis_probe/wow_1p3b/readouts`; `dinov3/[first-round output]/results/genesis_probe/cosmos25_2b/readouts`; `dinov3/[first-round output]/results/genesis_probe/minimax_h3/readouts`; `release_video_encoders/code/exp_genesis/readout/results/vjepa2_vitg_256/main/readouts`; `release_video_encoders/code/exp_genesis/readout/results/videomaev2_g/main/readouts`; `dinov3/[first-round output]/results/genesis_probe/vggt_1b_frame/readouts`; `dinov3/[first-round output]/results/genesis_probe/sam3_frame/readouts`; and 3 more
- Model configurations: 10 models of Table 3; wow_1p3b; cosmos25_2b; minimax_h3; vjepa2_vitg_256; videomaev2_g; vggt_1b_frame; sam3_frame; qwen3vl_8b_vis; moge2_vitl_frame; and 1 more
- Data splits: Genesis main set, 3 grouped partitions (seeds 91801/91802/91803; train/val/test 622/306/404, 622/314/396, 606/322/404); test rows only
- Readouts: standardize + PCA16 + ridge (alpha 1e-3..1e3); layer (and noise level) and alpha selected on validation MSE; refit on train+val; rank: per target average rank (ties averaged) -> mean over group targets -> rank (tied means share the best rank), from the printed 3-decimal values
- Readout files: `readouts/genesis_states_dynamics/table3_table14_first_round/wow_1p3b/`; `readouts/genesis_states_dynamics/table3_table14_first_round/cosmos25_2b/`; `readouts/genesis_states_dynamics/table3_table14_first_round/minimax_h3/`; `readouts/genesis_states_dynamics/table3_table14_first_round/vjepa2_vitg_256/`; `readouts/genesis_states_dynamics/table3_table14_first_round/videomaev2_g/`; `readouts/genesis_states_dynamics/table3_table14_first_round/vggt_1b_frame/`; and 4 more
- Prediction output reference paths: `predictions/genesis_states_dynamics/table3_table14_per_sample_predictions.csv`
- Code: `code/genesis_states_dynamics/first_round_pipeline/scripts/`; `replay/genesis_states_dynamics/replay_level1.py`; `code/genesis_states_dynamics/video_encoder_pipeline/exp_genesis/`

### Table 4

- TeX source: `tables/table_tactile_material.tex`; rows: 37 (rounding 23, exact 14).
- Original run directories: `release_tactile_encoders/work/outputs/S1/runs/sparsh-dinov2-base__inmain__patch_mean__L12/seed0/P1supcon`; `release_tactile_encoders/work/outputs/S1/runs/sparsh-mae-base__inmain__patch_mean__L12/seed0/P1supcon`; `release_tactile_encoders/work/outputs/S1/runs/sparsh-ijepa-base__inmain__patch_mean__L12/seed0/P1supcon`; `release_tactile_encoders/work/outputs/S1/runs/sparsh-vjepa-base__video4__patch_mean__L12/seed0/P1supcon`; `release_tactile_encoders/work/outputs/S1/runs/tvl-vitb__inofficial__patch_mean__L12/seed0/P1supcon`; `release_tactile_encoders/work/outputs/S1/runs/unitouch__official__patch_mean__Llast/seed0/P1supcon`; `release_tactile_encoders/work/outputs/S1/runs/anytouch__official__patch_mean__Llast/seed0/P1supcon`; `release_tactile_encoders/work/outputs/S1/runs/t3-large__official__patch_mean__Llast/seed0/P1supcon`; and 17 more
- Model configurations: sparsh-dinov2-base__inmain__patch_mean__L12 (final layer, patch-token mean, press = mean of 5 frames); sparsh-mae-base__inmain__patch_mean__L12 (final layer, patch-token mean, press = mean of 5 frames); sparsh-ijepa-base__inmain__patch_mean__L12 (final layer, patch-token mean, press = mean of 5 frames); sparsh-vjepa-base__video4__patch_mean__L12 (final layer, patch-token mean, press = mean of 5 frames); tvl-vitb__inofficial__patch_mean__L12 (final layer, patch-token mean, press = mean of 5 frames); unitouch__official__patch_mean__Llast (final layer, patch-token mean, press = mean of 5 frames); anytouch__official__patch_mean__Llast (final layer, patch-token mean, press = mean of 5 frames); t3-large__official__patch_mean__Llast (final layer, patch-token mean, press = mean of 5 frames); dinov2-vitb14__bgsub__patch_mean__L12 (final layer, patch-token mean, press = mean of 5 frames); mae-vitb16__bgsub__patch_mean__L12 (final layer, patch-token mean, press = mean of 5 frames); and 3 more
- Data splits: RCT first material partition (5 folds pooled; 13,770 positive / 68,850 negative test press pairs; manifests/audio_tactile/rct)
- Readouts: bias-free linear projection to 128-d, supervised contrastive loss; cosine similarity (no training); bias-free linear projection to 128-d, supervised contrastive loss + per-fold PCA to 768-d fitted on training materials
- Readout files: `readouts/audio_tactile/tactile/sparsh-dinov2-base__inmain__patch_mean__L12/`; `readouts/audio_tactile/tactile/sparsh-mae-base__inmain__patch_mean__L12/`; `readouts/audio_tactile/tactile/sparsh-ijepa-base__inmain__patch_mean__L12/`; `readouts/audio_tactile/tactile/sparsh-vjepa-base__video4__patch_mean__L12/`; `readouts/audio_tactile/tactile/tvl-vitb__inofficial__patch_mean__L12/`; `readouts/audio_tactile/tactile/unitouch__official__patch_mean__Llast/`; and 7 more
- Prediction output reference paths: `predictions/audio_tactile/tactile/sparsh-dinov2-base__inmain__patch_mean__L12/`; `predictions/audio_tactile/tactile/sparsh-mae-base__inmain__patch_mean__L12/`; `predictions/audio_tactile/tactile/sparsh-ijepa-base__inmain__patch_mean__L12/`; `predictions/audio_tactile/tactile/sparsh-vjepa-base__video4__patch_mean__L12/`; `predictions/audio_tactile/tactile/tvl-vitb__inofficial__patch_mean__L12/`; `predictions/audio_tactile/tactile/unitouch__official__patch_mean__Llast/`; and 7 more
- Code: `code/audio_tactile/tactile/engine/`

### Table 5

- TeX source: `tables/table_events_future.tex`; rows: 18 (exact 18).
- IntPhys2 (four physical laws, AUROC), SSv2 observed collisions (AUROC) and Genesis future states (test R2). The fixed future readouts used for the Genesis columns are released with the interventions area (`readouts/interventions_editors/fixed_future_heads/`).
- Original run directories: `baseline_runs/results/P0-6/intphys_v3/dinov3_vitl16_frame (readout heads: baseline_runs/C/intphys/vroot/diffusion_encoder/results/intphys_v3/dinov3_vitl16_frame/head_weights)`; `baseline_runs/results/P0-6/intphys_v3/vjepa21_vitl (readout heads: baseline_runs/C/intphys/vroot/diffusion_encoder/results/intphys_v3/vjepa21_vitl/head_weights)`; `baseline_runs/results/P0-6/intphys_v3/qwen3vl_8b_vis (readout heads: baseline_runs/C/intphys/vroot/diffusion_encoder/results/intphys_v3/qwen3vl_8b_vis/head_weights)`; `baseline_runs/results/P0-6/intphys_v3/vggt_1b_frame (readout heads: baseline_runs/C/intphys/vroot/diffusion_encoder/results/intphys_v3/vggt_1b_frame/head_weights)`; `baseline_runs/results/P0-6/intphys_v3/ltx25_22b (readout heads: baseline_runs/C/intphys/vroot/diffusion_encoder/results/intphys_v3/ltx25_22b/head_weights)`; `baseline_runs/results/P0-6/intphys_v3/cosmos25_2b (readout heads: baseline_runs/C/intphys/vroot/diffusion_encoder/results/intphys_v3/cosmos25_2b/head_weights)`; `baseline_runs/results/P0-2/dinov3_vitl16_frame`; `release_video_encoders/code/exp_ssv2/results/vjepa21_vitl`; and 10 more
- Model configurations: DINOv3 ViT-L/16; V-JEPA 2.1 ViT-L; Qwen3-VL-8B vision tower (pre-merger); VGGT-1B; LTX-2.5; Cosmos-Predict2.5-2B (post-trained)
- Data splits: IntPhys2 Main: 1,012 clips / 253 possible-impossible quadruplets; 5 outer folds grouped by quadruplet x 3 repetition seeds (splits intphys2/sgkf5_seed0..2); manifests/events_physion_depth/intphys/; SSv2 rule-labelled collision subset: train 1,600 / dev 320 (original train part) / test 400 (original validation part), balanced; manifests/events_physion_depth/ssv2/splits.csv; Genesis main set; mass scene (Disp. = future displacement) and rotation scene (Ang. = future signed angular velocity, Rot. = future signed accumulated rotation); 3 grouped splits (seeds 91801-91803)
- Readouts: windowed MIL readout (R2-LSE: per-time-step MLP on standardized features + preceding-step difference, log-sum-exp pooling); layer/sigma/pool/hyper-parameters selected in inner folds; per-law AUROC of out-of-fold logits, mean of 3 seeds; attention pooling readout (R3), 3 training seeds (20261015-17) probability ensemble; layer / queries / threshold selected on dev only; test evaluated once; fixed future readout: standardized features -> PCA16 -> ridge; layer and alpha selected on validation, refit on train+val; test R2 averaged over 3 splits
- Readout files: `readouts/events_physion_depth/ssv2/dinov3_vitl16_frame/`; `readouts/events_physion_depth/ssv2/vjepa21_vitl/`; `readouts/events_physion_depth/ssv2/qwen3vl_8b_vis/`; `readouts/events_physion_depth/ssv2/vggt_1b_frame/`; `readouts/events_physion_depth/ssv2/ltx25_22b/`; `readouts/events_physion_depth/ssv2/cosmos25_2b_post/`; and 12 more
- Prediction output reference paths: `predictions/events_physion_depth/ssv2/ssv2_collision_predictions.csv`; `predictions/events_physion_depth/intphys/dinov3_vitl16_frame/`; `predictions/events_physion_depth/intphys/vjepa21_vitl/`; `predictions/events_physion_depth/intphys/qwen3vl_8b_vis/`; `predictions/events_physion_depth/intphys/vggt_1b_frame/`; `predictions/events_physion_depth/intphys/ltx25_22b/`; and 7 more
- Code: `code/events_physion_depth/intphys/run_readout_v3.py`; `code/events_physion_depth/ssv2/readout/`; `code/events_physion_depth/ssv2/run_readout.py`; `code/interventions_editors`; `code/genesis_states_dynamics/rerun_pipeline/readout`

### Figure 2

- TeX source: `figures/figure_probing_techniques_1.tex`, `figures/figure_probing_techniques_1.tex (figures/figure_probing_techniques_1.pdf)`; rows: 29 (rounding 28, mismatch 1).
- Same data as Table 20 (final-block linear vs MLP readouts). The LTX-2.5 mass point comes from the full-PACO supplementary run; the LTX-2.5 material point is discussed under "Known discrepancies".
- Original run directories: `paper_runs_20261112_full_paco/results/ltx25_22b/lw_mass`; `paper_runs_20261106_layerwise/results/paco_material/ltx25_22b (previous 31,274-instance subset)`
- Model configurations: LTX-2.5 final block (layer 48), noise 0.420
- Data splits: ABO mass: 2,049 images, train 1,627 / validation 206 / random-split test 216; held-out categories = 49 leave-one-category-out folds (2,045 images); same samples as DINOv3/MAE; previous LTX-2.5 instance subset (31,274 instances; 8,229 seen-material test pairs), not the common set
- Readouts: linear vs MLP, final block; ridge / MLP; LDA / MLP
- Readout files: `paco_material_abo_mass/readouts/ltx25/abo_mass_layerwise/`
- Prediction output reference paths: `paco_material_abo_mass/predictions/ltx25/abo_mass_layerwise/`; `paco_material_abo_mass/predictions/ltx25/paco_layerwise/`
- Code: `code/visual_properties_layers_scale/probe_repo/scripts/`; `code/visual_properties_layers_scale/layerwise/genesis_friction/`; `paco_material_abo_mass/replay/replay_level1.py`

### Figure 3

- TeX source: `figures/figure_model_layers.tex`, `figures/figure_model_layers.tex (figures/figure_model_layers_combined.pdf)`; rows: 32 (exact 31, mismatch 1).
- Layer-wise curves of six models on four tasks. The LTX-2.5 mass curves come from the full-PACO supplementary run; the LTX-2.5 material curves are discussed under "Known discrepancies".
- Original run directories: `paper_runs_20261106_layerwise/results`; `paper_runs_20261112_full_paco/results/ltx25_22b/lw_mass`; `paper_runs_20261106_layerwise/results/paco_material/ltx25_22b (previous 31,274-instance subset)`
- Model configurations: layer all blocks; LTX-2.5 layers 1-48, noise 0.420, input 256; LTX-2.5 layers 1-48, noise 0.420, input 512
- Data splits: ABO mass: 2,049 images, train 1,627 / validation 206 / random-split test 216; held-out categories = 49 leave-one-category-out folds (2,045 images); same samples as DINOv3/MAE; previous LTX-2.5 instance subset, not the common set
- Readouts: ridge; lda; ridge / MLP; LDA / MLP
- Readout files: `readouts/visual_properties_layers_scale/layerwise/`; `paco_material_abo_mass/readouts/ltx25/abo_mass_layerwise/`
- Prediction output reference paths: `predictions/visual_properties_layers_scale/layerwise/layerwise_all.csv`; `paco_material_abo_mass/predictions/ltx25/abo_mass_layerwise/`; `paco_material_abo_mass/predictions/ltx25/paco_layerwise/metrics_R3_allkeys.csv`; `paco_material_abo_mass/predictions/ltx25/paco_layerwise_mlp/`
- Code: `code/visual_properties_layers_scale/layerwise/genesis_friction/`; `code/visual_properties_layers_scale/layerwise/image_properties/`; `paco_material_abo_mass/code/tasks/21_ltx25_ro_lw_mass_ridge.sh`

### Figure 4

- TeX source: `figures/figure_model_size.tex (figures/figure_model_size.pdf)`; rows: 36 (rounding 36).
- Model size (linear readouts, final block) for the DINOv3 and V-JEPA 2.1 families; Figure 11 adds the MLP readouts.
- Original run directories: `paper_runs_20261106_layerwise/results/genesis_friction/dinov3_vits16`; `paper_runs_20261106_layerwise/results/genesis_friction/dinov3_vitb16`; `paper_runs_20261106_layerwise/results/genesis_friction/dinov3_vitl16`; `paper_runs_20261106_layerwise/results/genesis_friction/dinov3_vith16plus`; `paper_runs_20261106_layerwise/results/genesis_friction/dinov3_vit7b16`; `paper_runs_20261106_layerwise/results/genesis_friction/vjepa21_vitb`; `paper_runs_20261106_layerwise/results/genesis_friction/vjepa21_vitl`; `paper_runs_20261106_layerwise/results/genesis_friction/vjepa21_vitg`; and 19 more
- Model configurations: vjepa21_vitb; vjepa21_vitl; vjepa21_vitg; dinov3_vits16; dinov3_vitb16; dinov3_vitl16; dinov3_vith16plus; dinov3_vit7b16; vjepa21_vitG; dinov3_vits16 L12; and 9 more
- Data splits: -
- Readouts: linear
- Readout files: `readouts/visual_properties_layers_scale/single_image/dinov3_vits16/`; `readouts/visual_properties_layers_scale/single_image/dinov3_vitb16/`; `readouts/visual_properties_layers_scale/single_image/dinov3_vith16plus/`; `readouts/visual_properties_layers_scale/single_image/dinov3_vit7b16/`; `readouts/visual_properties_layers_scale/single_image/vjepa21_vitb/`; `readouts/visual_properties_layers_scale/layerwise/vjepa21_vitl/`; and 13 more
- Prediction output reference paths: `predictions/visual_properties_layers_scale/single_image/dinov3_vits16/`; `predictions/visual_properties_layers_scale/single_image/dinov3_vitb16/`; `predictions/visual_properties_layers_scale/single_image/dinov3_vith16plus/`; `predictions/visual_properties_layers_scale/single_image/dinov3_vit7b16/`; `predictions/visual_properties_layers_scale/single_image/vjepa21_vitb/`; `predictions/visual_properties_layers_scale/layerwise/vjepa21_vitl/`; and 14 more
- Code: `code/visual_properties_layers_scale/probe_repo/scripts/`; `code/visual_properties_layers_scale/layerwise/genesis_friction/`; `code/visual_properties_layers_scale/single_image_video_encoders/`; `code/visual_properties_layers_scale/layerwise/image_properties/`

### Figure 5

- TeX source: `figures/figure_observation_controls.tex`; rows: 180 (exact 177, rounding 3).
- Fixed-readout loss and Refit heat strips; the original plotting script was not found, a reconstructed plotting script is released with the area code.
- Original run directories: `temporal_and_shape_controls/results/genesis_时序/cells.csv`; `reverse_view_and_material_controls/results/genesis_倒放与机位/cells.csv`; `genesis_material_readouts/results/genesis_材质/cells.csv`; `temporal_and_shape_controls/results/genesis_新形状/cells.csv`
- Model configurations: DINOv3 ViT-L/16; V-JEPA 2.1 ViT-L; Qwen3-VL-8B vision tower (pre-merger); VGGT-1B; LTX-2.5 (noise level t671); Cosmos-Predict2.5-2B post-trained (noise level t671)
- Data splits: Genesis main set, friction batch (128 videos, 32 groups); grouped splits seeds 91801/91802/91803 (train/val/test ~1/2, 1/4, 1/4 of groups); test split; mean of 3 splits; Genesis main set, mass batch (100 videos, 25 groups); grouped splits seeds 91801/91802/91803 (train/val/test ~1/2, 1/4, 1/4 of groups); test split; mean of 3 splits; Genesis synthetic materials, original-shape design; synthetic-material design (288 videos, 48 groups); grouped splits seeds 91801/91802/91803 (train/val/test ~1/2, 1/4, 1/4 of groups); test split; mean of 3 splits; Genesis synthetic materials, new-shape design (box/cylinder); synthetic-material design (288 videos, 48 groups); grouped splits seeds 91801/91802/91803 (train/val/test ~1/2, 1/4, 1/4 of groups); test split; mean of 3 splits; Genesis main set, constant-velocity batch (192 videos, 48 groups); grouped splits seeds 91801/91802/91803 (train/val/test ~1/2, 1/4, 1/4 of groups); test split; mean of 3 splits; and 4 more
- Readouts: MLP (standardise -> PCA16 -> 16-128-out, wd/epochs selected on validation); Fixed: head trained on the original condition, applied unchanged; MLP (standardise -> PCA16 -> 16-128-out, wd/epochs selected on validation); Refit: retrained and layer reselected on this condition
- Readout files: `readouts/observation_controls/genesis_regression/fixed/`; `readouts/observation_controls/genesis_regression/refit/`; `readouts/observation_controls/genesis_material/fixed/`; `readouts/observation_controls/genesis_material/refit/`
- Prediction output reference paths: `predictions/observation_controls/genesis_regression_predictions.csv.gz`; `predictions/observation_controls/genesis_material_predictions.csv.gz`
- Code: `code/observation_controls/project/temporal_and_shape_controls/`; `code/observation_controls/project/genesis_material_readouts/`; `code/observation_controls/project/reverse_view_and_material_controls/`

### Figure 6(a)

- TeX source: `figures/figure_deletion_friction.tex (figures/figure_intervention_v4.pdf)`; rows: 1 (exact 1).
- The original plotting script was not found; a reconstructed script redraws the panel after the experiment output tables have been generated (`code/interventions_editors/figures/`).
- Original run directories: `baseline_runs/results/X2 (x2_mean.csv)`; `temporal_and_shape_controls/results/删除交换_全空间随机对照`; `plotting script not found`
- Model configurations: 6 models, pooled edits in the PCA16 space of the fixed future heads
- Data splits: Genesis main set, mass/friction/rotation; 3 grouped partitions
- Readouts: fixed future head; fixed context heads
- Readout files: `readouts/interventions_editors/fixed_future_heads/`; `readouts/interventions_editors/fixed_context_heads/`
- Prediction output reference paths: `predictions/interventions_editors/pooled/main/`; `code/interventions_editors/figures/figure6ab_data.csv`
- Code: `code/interventions_editors/figures/make_figure6ab_data.py`; `code/interventions_editors/figures/plot_figure6ab.py`

### Figure 6(b)

- TeX source: `figures/figure_deletion_friction.tex (figures/figure_intervention_v4.pdf)`; rows: 1 (exact 1).
- Original run directories: `baseline_runs/results/X2 (x2_mean.csv)`; `temporal_and_shape_controls/results/删除交换_全空间随机对照`; `plotting script not found`
- Model configurations: 6 models, pooled edits in the PCA16 space of the fixed future heads
- Data splits: Genesis main set, mass/friction/rotation; 3 grouped partitions
- Readouts: fixed future head; fixed context heads
- Readout files: `readouts/interventions_editors/fixed_future_heads/`; `readouts/interventions_editors/fixed_context_heads/`
- Prediction output reference paths: `predictions/interventions_editors/pooled/main/`; `code/interventions_editors/figures/figure6ab_data.csv`
- Code: `code/interventions_editors/figures/make_figure6ab_data.py`; `code/interventions_editors/figures/plot_figure6ab.py`

### Figure 6(c)

- TeX source: `figures/figure_deletion_friction.tex (figures/figure_intervention_v4.pdf)`; rows: 4 (exact 4).
- Native V-JEPA 2.1-L predictor; reconstructed plotting script `code/interventions_editors/figures/plot_figure6c.py`.
- Original run directories: `baseline_runs/results/P0-7 (edits_main/<scene>_<seed>/<var>/preds.npz, summary.json`; `expB_seedmean.csv weights=main`; `heads/`; `heads/leace/main_clsleace)`
- Model configurations: V-JEPA 2.1 ViT-L native encoder + frozen native predictor
- Data splits: Genesis main set, friction task; test split of 3 grouped partitions (seeds 91801-91803), 32 test videos each
- Readouts: fixed future head future__future_displacement
- Readout files: `readouts/interventions_editors/native_vjepa21/heads/`
- Prediction output reference paths: `predictions/interventions_editors/native/runs/`
- Code: `code/interventions_editors/figures/plot_figure6c.py`

### Table 6

- TeX source: `appendix/b_models.tex`; rows: 19 (exact 19).
- Visual model list and coverage; provenance (official entry, revision, loading configuration) is in `MODEL_SOURCES.csv` / `MODEL_SOURCES.md` and `model_loading/`.
- Original run directories: -
- Model configurations: dinov3_vitl16; mae_vitl16; siglip2_base_512; vjepa2_vitl_256; vjepa2_vitg_256; vjepa21_vitl; videomaev2_g; videoprism_l; flux_schnell; minimax_h3; and 8 more
- Data splits: -
- Readouts: -
- Readout files: -
- Prediction output reference paths: -
- Code: `MODEL_SOURCES.csv`; `model_loading/configs/image_geometry.json`; `model_loading/configs/video.json`; `model_loading/configs/generative.json`; `model_loading/configs/tactile.json`

### Table 7

- TeX source: `appendix/b_models.tex`; rows: 22 (exact 22).
- Original run directories: `release_tactile_encoders/work/outputs/S1/runs/*/seed0/P1supcon/rows_train.csv (feat_dim) and outputs/setup_*/extract_meta.json`; `release_audio_encoders/work/audio_encoder/outputs/ri (extraction summaries)`
- Model configurations: BEATs; AudioMAE; AST; Whisper-large-v3; Qwen2.5-Omni (audio); Random BEATs; SPARSH-DINO ViT-S; SPARSH-DINO ViT-B; SPARSH-DINOv2 ViT-B; SPARSH-MAE ViT-B; and 12 more
- Data splits: RCT; 2-s RealImpact clips
- Readouts: -
- Readout files: -
- Prediction output reference paths: -
- Code: `code/audio_tactile/tactile/engine/`; `code/audio_tactile/tactile/scripts/`; `code/audio_tactile/audio/src/`

### Table 8

- TeX source: `appendix/c_datasets.tex`; rows: 11 (exact 11).
- Original run directories: `Genesis main data package (locked manifest)`
- Model configurations: -
- Data splits: all 1,332 trajectories
- Readouts: -
- Readout files: -
- Prediction output reference paths: -
- Code: `code/genesis_states_dynamics/data_generation/high_contrast_motion/`; `replay/genesis_states_dynamics/replay_level1.py`

### Table 9

- TeX source: `appendix/tables/F.1.tex`; rows: 7 (exact 7).
- Original run directories: `release_video_encoders/tables_v2/scripts (control computation)`; `datasets/physionpp/meta/trials.parquet`; `release_video_encoders/code/exp_physionpp/results/vjepa2_vitl_256`; `release_video_encoders/code/exp_physionpp/results/vjepa21_vitl`; `release_video_encoders/code/exp_physionpp/results/videomaev2_g`; `release_video_encoders/code/exp_physionpp/results/videoprism_l`; `release_video_encoders/code/exp_physionpp/results/qwen3vl_8b_vis`
- Model configurations: no model (label-only control); V-JEPA 2 ViT-L 256-res checkpoint, 32 frames at 384 px; V-JEPA 2.1 ViT-L, 32 frames at 384 px; VideoMAEv2 ViT-g, 32 frames at 392 px; VideoPrism Large, 32 frames padded to 396 px; Qwen3-VL-8B vision tower (pre-merger), 32 frames at 384 px
- Data splits: readout 133 clips (5-fold CV) / official test 128 clips (mass_collision + mass_waterpush)
- Readouts: ridge on time-mean features, mask pooling, layer 17 (0-based), alpha 0.1; StandardScaler fitted on readout clips; ridge on time-mean features, concat pooling, layer 14, alpha 0.1; StandardScaler fitted on readout clips; ridge on time-mean features, mask pooling, layer 39, alpha 100; StandardScaler fitted on readout clips; ridge on time-mean features, concat pooling, layer 27, alpha 316.2; StandardScaler fitted on readout clips; and 3 more
- Readout files: `readouts/events_physion_depth/physion/vjepa2_vitl_256/`; `readouts/events_physion_depth/physion/vjepa21_vitl/`; `readouts/events_physion_depth/physion/videomaev2_g/`; `readouts/events_physion_depth/physion/videoprism_l/`; `readouts/events_physion_depth/physion/qwen3vl_8b_vis/`
- Prediction output reference paths: `manifests/events_physion_depth/physion/trials.parquet`; `predictions/events_physion_depth/physion/vjepa2_vitl_256/`; `predictions/events_physion_depth/physion/vjepa21_vitl/`; `predictions/events_physion_depth/physion/videomaev2_g/`; `predictions/events_physion_depth/physion/videoprism_l/`; `predictions/events_physion_depth/physion/qwen3vl_8b_vis/`
- Code: `code/events_physion_depth/physion/readout_physionpp.py`; `code/events_physion_depth/physion/physion_controls.py`

### Table 10

- TeX source: `appendix/tables/F.2.tex`; rows: 39 (rounding 27, exact 12).
- Original run directories: `dinov3/probe_repo/results/v2_fair/material/abo/dinov3_vitl16`; `dinov3/probe_repo/results/v2_fair/material/abo/mae_vitl16`; `dinov3/probe_repo/results/v2_fair/material/abo/siglip2_base_512`; `baseline_runs/results/A_v2f/material/abo/vjepa21_vitl`; `baseline_runs/results/A_v2f/material/abo/videomaev2_g`; `baseline_runs/results/A_v2f/material/abo/qwen3vl_8b_vis`; `dinov3/probe_repo/results/v2_fair/material/abo/moge2_vitl`; `dinov3/probe_repo/results/v2_fair/material/abo/vggt_1b`; and 1 more
- Model configurations: layer L24; dinov3_vitl16; mae_vitl16; siglip2_base_512; vjepa21_vitl; videomaev2_g; qwen3vl_8b_vis; moge2_vitl; vggt_1b; sam3; and 5 more
- Data splits: ABO seen-material test pairs (3,158); ABO 4 material hold-out folds, unseen-unseen pairs, mean of folds (12,695 pairs); ABO same-category test pairs (1,455)
- Readouts: LDA (R3)
- Readout files: `readouts/visual_properties_layers_scale/single_image/dinov3_vitl16/`; `readouts/visual_properties_layers_scale/single_image/mae_vitl16/`; `readouts/visual_properties_layers_scale/single_image/siglip2_base_512/`; `readouts/visual_properties_layers_scale/single_image/vjepa21_vitl/`; `readouts/visual_properties_layers_scale/single_image/videomaev2_g/`; `readouts/visual_properties_layers_scale/single_image/qwen3vl_8b_vis/`; and 3 more
- Prediction output reference paths: `predictions/visual_properties_layers_scale/single_image/dinov3_vitl16/`; `predictions/visual_properties_layers_scale/single_image/mae_vitl16/`; `predictions/visual_properties_layers_scale/single_image/siglip2_base_512/`; `predictions/visual_properties_layers_scale/single_image/vjepa21_vitl/`; `predictions/visual_properties_layers_scale/single_image/videomaev2_g/`; `predictions/visual_properties_layers_scale/single_image/qwen3vl_8b_vis/`; and 3 more
- Code: `code/visual_properties_layers_scale/probe_repo/scripts/`; `code/visual_properties_layers_scale/single_image_video_encoders/`

### Table 11

- TeX source: `appendix/tables/F.3.tex`; rows: 72 (rounding 55, exact 17).
- Original run directories: `release_tactile_encoders/work/outputs/S1/runs/sparsh-dino-base__inmain__patch_mean__L12/seed0/P1supcon`; `release_tactile_encoders/work/outputs/S1/runs/sparsh-dino-small__inmain__patch_mean__L12/seed0/P1supcon`; `release_tactile_encoders/work/outputs/S1/runs/sparsh-dinov2-base__inmain__patch_mean__L12/seed0/P1supcon`; `release_tactile_encoders/work/outputs/S1/runs/sparsh-mae-base__inmain__patch_mean__L12/seed0/P1supcon`; `release_tactile_encoders/work/outputs/S1/runs/sparsh-ijepa-base__inmain__patch_mean__L12/seed0/P1supcon`; `release_tactile_encoders/work/outputs/S1/runs/sparsh-vjepa-base__video4__patch_mean__L12/seed0/P1supcon`; `release_tactile_encoders/work/outputs/S1/runs/tvl-vitb__inofficial__patch_mean__L12/seed0/P1supcon`; `release_tactile_encoders/work/outputs/S1/runs/unitouch__official__patch_mean__Llast/seed0/P1supcon`; and 22 more
- Model configurations: sparsh-dino-base__inmain__patch_mean__L12 (final layer, patch-token mean, press = mean of 5 frames); sparsh-dino-small__inmain__patch_mean__L12 (final layer, patch-token mean, press = mean of 5 frames); sparsh-dinov2-base__inmain__patch_mean__L12 (final layer, patch-token mean, press = mean of 5 frames); sparsh-mae-base__inmain__patch_mean__L12 (final layer, patch-token mean, press = mean of 5 frames); sparsh-ijepa-base__inmain__patch_mean__L12 (final layer, patch-token mean, press = mean of 5 frames); sparsh-vjepa-base__video4__patch_mean__L12 (final layer, patch-token mean, press = mean of 5 frames); tvl-vitb__inofficial__patch_mean__L12 (final layer, patch-token mean, press = mean of 5 frames); unitouch__official__patch_mean__Llast (final layer, patch-token mean, press = mean of 5 frames); anytouch__official__patch_mean__Llast (final layer, patch-token mean, press = mean of 5 frames); t3-large__official__patch_mean__Llast (final layer, patch-token mean, press = mean of 5 frames); and 5 more
- Data splits: RCT first material partition (5 folds pooled; 13,770 positive / 68,850 negative test press pairs; manifests/audio_tactile/rct)
- Readouts: bias-free linear projection to 128-d, supervised contrastive loss; cosine similarity (no training); cosine similarity (no training) + per-fold PCA to 768-d fitted on training materials; bias-free linear projection to 128-d, supervised contrastive loss + per-fold PCA to 768-d fitted on training materials
- Readout files: `readouts/audio_tactile/tactile/sparsh-dino-base__inmain__patch_mean__L12/`; `readouts/audio_tactile/tactile/sparsh-dino-small__inmain__patch_mean__L12/`; `readouts/audio_tactile/tactile/sparsh-dinov2-base__inmain__patch_mean__L12/`; `readouts/audio_tactile/tactile/sparsh-mae-base__inmain__patch_mean__L12/`; `readouts/audio_tactile/tactile/sparsh-ijepa-base__inmain__patch_mean__L12/`; `readouts/audio_tactile/tactile/sparsh-vjepa-base__video4__patch_mean__L12/`; and 9 more
- Prediction output reference paths: `predictions/audio_tactile/tactile/sparsh-dino-base__inmain__patch_mean__L12/`; `predictions/audio_tactile/tactile/sparsh-dino-small__inmain__patch_mean__L12/`; `predictions/audio_tactile/tactile/sparsh-dinov2-base__inmain__patch_mean__L12/`; `predictions/audio_tactile/tactile/sparsh-mae-base__inmain__patch_mean__L12/`; `predictions/audio_tactile/tactile/sparsh-ijepa-base__inmain__patch_mean__L12/`; `predictions/audio_tactile/tactile/sparsh-vjepa-base__video4__patch_mean__L12/`; and 9 more
- Code: `code/audio_tactile/tactile/engine/`

### Table 12

- TeX source: `appendix/tables/F.4.tex`; rows: 22 (rounding 16, exact 6).
- Original run directories: `release_audio_encoders/extracted/audio_encoder/outputs/ri_probe/material_l4812_enc`; `release_audio_encoders/extracted/audio_encoder/outputs/ri_probe/material_l4812_enc2`; `release_audio_encoders/extracted/audio_encoder/outputs/ri_probe/material_l4812`
- Model configurations: BEATs; AudioMAE; AST; Whisper-large-v3; Qwen2.5-Omni (audio encoder); Random BEATs (seed 0)
- Data splits: RealImpact 28 objects, 4 material held-out folds x 3 initialisations; 400,000 balanced test pairs per fold (manifests/audio_tactile/realimpact/material_heldout_test_pairs.npz)
- Readouts: linear_projection_256
- Readout files: `readouts/audio_tactile/audio/material_heldout_linear_projection/`
- Prediction output reference paths: `predictions/audio_tactile/audio/material_heldout_linear_projection/`
- Code: `code/audio_tactile/audio/src/`

### Table 13

- TeX source: `appendix/tables/F.5.tex`; rows: 22 (rounding 15, exact 7).
- Original run directories: `release_audio_encoders/work/audio_encoder/outputs/ri_probe_new/material_multiclass_enc`; `release_audio_encoders/extracted/audio_encoder/outputs/ri_probe/material_multiclass`
- Model configurations: BEATs; AudioMAE; AST; Whisper-large-v3; Qwen2.5-Omni (audio encoder); Random BEATs (seed 0); Log-mel statistics; Majority class
- Data splits: RealImpact 28 objects / 16,800 clips, 5 material-stratified object-held-out folds (splits_material.json, split=looobj); validation objects of each fold
- Readouts: linear_logistic; majority_class
- Readout files: `readouts/audio_tactile/audio/material_multiclass_object_heldout_linear/`
- Prediction output reference paths: `predictions/audio_tactile/audio/material_multiclass_object_heldout_linear/`
- Code: `code/audio_tactile/audio/src/`

### Table 14

- TeX source: `appendix/tables/F.6.tex`; rows: 10 (exact 10).
- Original run directories: `dinov3/[first-round output]/results/genesis_probe/wow_1p3b/readouts`; `dinov3/[first-round output]/results/genesis_probe/cosmos25_2b/readouts`; `dinov3/[first-round output]/results/genesis_probe/minimax_h3/readouts`; `release_video_encoders/code/exp_genesis/readout/results/vjepa2_vitg_256/main/readouts`; `release_video_encoders/code/exp_genesis/readout/results/videomaev2_g/main/readouts`; `dinov3/[first-round output]/results/genesis_probe/vggt_1b_frame/readouts`; `dinov3/[first-round output]/results/genesis_probe/sam3_frame/readouts`; `release_video_encoders/code/exp_genesis/readout/results/qwen3vl_8b_vis/main/readouts`; and 2 more
- Model configurations: wow_1p3b; cosmos25_2b; minimax_h3; vjepa2_vitg_256; videomaev2_g; vggt_1b_frame; sam3_frame; qwen3vl_8b_vis; moge2_vitl_frame; dinov3_vitl16_frame
- Data splits: Genesis main set, 3 grouped partitions (seeds 91801/91802/91803; train/val/test 622/306/404, 622/314/396, 606/322/404); test rows only
- Readouts: standardize + PCA16 + ridge (alpha 1e-3..1e3); layer (and noise level) and alpha selected on validation MSE; refit on train+val
- Readout files: `readouts/genesis_states_dynamics/table3_table14_first_round/wow_1p3b/`; `readouts/genesis_states_dynamics/table3_table14_first_round/cosmos25_2b/`; `readouts/genesis_states_dynamics/table3_table14_first_round/minimax_h3/`; `readouts/genesis_states_dynamics/table3_table14_first_round/vjepa2_vitg_256/`; `readouts/genesis_states_dynamics/table3_table14_first_round/videomaev2_g/`; `readouts/genesis_states_dynamics/table3_table14_first_round/vggt_1b_frame/`; and 4 more
- Prediction output reference paths: `predictions/genesis_states_dynamics/table3_table14_per_sample_predictions.csv`
- Code: `code/genesis_states_dynamics/first_round_pipeline/scripts/`; `replay/genesis_states_dynamics/replay_level1.py`; `code/genesis_states_dynamics/video_encoder_pipeline/exp_genesis/`

### Table 15

- TeX source: `appendix/tables/F.7.tex`; rows: 6 (exact 6).
- Original run directories: `baseline_runs/results/P0-3/readouts/dinov3_vitl16/readouts (direction_*_pca16_ordered_delta)`; `CI file baseline_runs/results/P1-5/per_label_ci_dinov3_vitl16.csv`; `baseline_runs/results/P0-3/readouts/vjepa21_vitl/readouts (direction_*_pca16_ordered_delta)`; `CI file baseline_runs/results/P1-5/per_label_ci_vjepa21_vitl.csv`; `baseline_runs/results/P0-3/readouts/qwen3vl_8b_vis/readouts (direction_*_pca16_ordered_delta)`; `CI file baseline_runs/results/P1-5/per_label_ci_qwen3vl_8b_vis.csv`; `baseline_runs/results/P0-3/readouts/vggt_1b/readouts (direction_*_pca16_ordered_delta)`; `CI file baseline_runs/results/P1-5/per_label_ci_vggt_1b.csv`; and 4 more
- Model configurations: dinov3_vitl16; vjepa21_vitl; qwen3vl_8b_vis; vggt_1b; ltx25_22b; cosmos25_2b
- Data splits: direction scenario: 128 fixed test trajectories with held-out angles; 64 train / 32 val per partition; 3 partitions
- Readouts: standardize + PCA16 + ridge predicting (cos, sin); layer and alpha selected on validation; angular MAE in degrees; CI = 2.5/97.5 percentiles of a 1000-replicate test-group bootstrap (rng 20261105) averaged over partitions
- Readout files: `readouts/genesis_states_dynamics/table15_direction/dinov3_vitl16/`; `readouts/genesis_states_dynamics/table15_direction/vjepa21_vitl/`; `readouts/genesis_states_dynamics/table15_direction/qwen3vl_8b_vis/`; `readouts/genesis_states_dynamics/table15_direction/vggt_1b/`; `readouts/genesis_states_dynamics/table15_direction/ltx25_22b/`; `readouts/genesis_states_dynamics/table15_direction/cosmos25_2b/`
- Prediction output reference paths: `predictions/genesis_states_dynamics/table15_direction_per_sample_predictions.csv`
- Code: `code/genesis_states_dynamics/rerun_pipeline/readout/`; `code/genesis_states_dynamics/rerun_pipeline/analysis/`; `replay/genesis_states_dynamics/replay_level1.py`

### Table 16

- TeX source: `appendix/tables/F.8.tex`; rows: 7 (exact 7).
- Original run directories: `release_video_encoders/tables_v2/scripts (control computation)`; `datasets/physionpp/meta/trials.parquet`; `release_video_encoders/code/exp_physionpp/results/vjepa2_vitl_256`; `release_video_encoders/code/exp_physionpp/results/vjepa21_vitl`; `release_video_encoders/code/exp_physionpp/results/videomaev2_g`; `release_video_encoders/code/exp_physionpp/results/videoprism_l`; `release_video_encoders/code/exp_physionpp/results/qwen3vl_8b_vis`
- Model configurations: no model (label-only control); V-JEPA 2 ViT-L 256-res checkpoint, 32 frames at 384 px; V-JEPA 2.1 ViT-L, 32 frames at 384 px; VideoMAEv2 ViT-g, 32 frames at 392 px; VideoPrism Large, 32 frames padded to 396 px; Qwen3-VL-8B vision tower (pre-merger), 32 frames at 384 px
- Data splits: readout 800 clips (5-fold CV) / official test 768 clips (10 scenes)
- Readouts: scene mean of readout clips; ridge on time-mean features, mask pooling, layer 20, alpha 31.6; StandardScaler fitted on readout clips; ridge on time-mean features, mask pooling, layer 21, alpha 100; StandardScaler fitted on readout clips; ridge on time-mean features, concat pooling, layer 13, alpha 316.2; StandardScaler fitted on readout clips; and 2 more
- Readout files: `readouts/events_physion_depth/physion/vjepa2_vitl_256/`; `readouts/events_physion_depth/physion/vjepa21_vitl/`; `readouts/events_physion_depth/physion/videomaev2_g/`; `readouts/events_physion_depth/physion/videoprism_l/`; `readouts/events_physion_depth/physion/qwen3vl_8b_vis/`
- Prediction output reference paths: `manifests/events_physion_depth/physion/trials.parquet`; `predictions/events_physion_depth/physion/vjepa2_vitl_256/`; `predictions/events_physion_depth/physion/vjepa21_vitl/`; `predictions/events_physion_depth/physion/videomaev2_g/`; `predictions/events_physion_depth/physion/videoprism_l/`; `predictions/events_physion_depth/physion/qwen3vl_8b_vis/`
- Code: `code/events_physion_depth/physion/readout_physionpp.py`; `code/events_physion_depth/physion/physion_controls.py`

### Table 17

- TeX source: `appendix/tables/F.9.tex`; rows: 22 (rounding 16, exact 6).
- Original run directories: `release_audio_encoders/extracted/audio_encoder/outputs/ri_probe/distance_l4812`; `release_audio_encoders/extracted/audio_encoder/outputs/ri_probe/distance_l4812_enc`; `release_audio_encoders/work/audio_encoder/outputs/ri_probe_new/distance_whisper_fill`; `release_audio_encoders/extracted/audio_encoder/outputs/ri_probe/distance_l4812_enc2`
- Model configurations: BEATs; AudioMAE; AST; Whisper-large-v3; Qwen2.5-Omni (audio encoder); Random BEATs (seed 0); Log-mel statistics; RMS level
- Data splits: RealImpact central microphone (mic index 7), 34 objects, 5 object-held-out folds x 3 seeds (manifests/audio_tactile/realimpact/splits_distance.json); validation objects of each fold
- Readouts: linear_logistic
- Readout files: `readouts/audio_tactile/audio/distance_central_mic_linear/`
- Prediction output reference paths: `predictions/audio_tactile/audio/distance_central_mic_linear/`
- Code: `code/audio_tactile/audio/src/`

### Table 18

- TeX source: `appendix/tables/F.10.tex`; rows: 6 (exact 6).
- Original run directories: `baseline_runs/results/P0-6/intphys_v3/dinov3_vitl16_frame (readout heads: baseline_runs/C/intphys/vroot/diffusion_encoder/results/intphys_v3/dinov3_vitl16_frame/head_weights)`; `baseline_runs/results/P0-6/intphys_v3/vjepa21_vitl (readout heads: baseline_runs/C/intphys/vroot/diffusion_encoder/results/intphys_v3/vjepa21_vitl/head_weights)`; `baseline_runs/results/P0-6/intphys_v3/qwen3vl_8b_vis (readout heads: baseline_runs/C/intphys/vroot/diffusion_encoder/results/intphys_v3/qwen3vl_8b_vis/head_weights)`; `baseline_runs/results/P0-6/intphys_v3/vggt_1b_frame (readout heads: baseline_runs/C/intphys/vroot/diffusion_encoder/results/intphys_v3/vggt_1b_frame/head_weights)`; `baseline_runs/results/P0-6/intphys_v3/ltx25_22b (readout heads: baseline_runs/C/intphys/vroot/diffusion_encoder/results/intphys_v3/ltx25_22b/head_weights)`; `baseline_runs/results/P0-6/intphys_v3/cosmos25_2b (readout heads: baseline_runs/C/intphys/vroot/diffusion_encoder/results/intphys_v3/cosmos25_2b/head_weights)`
- Model configurations: DINOv3 ViT-L/16; V-JEPA 2.1 ViT-L; Qwen3-VL-8B vision tower (pre-merger); VGGT-1B; LTX-2.5; Cosmos-Predict2.5-2B (post-trained)
- Data splits: IntPhys2 Main: 1,012 clips / 253 possible-impossible quadruplets; 5 outer folds grouped by quadruplet x 3 repetition seeds (splits intphys2/sgkf5_seed0..2); manifests/events_physion_depth/intphys/
- Readouts: R0 = time-mean linear logistic; R1 = time-statistics MLP; R2-LSE = windowed MIL with log-sum-exp; R3 = attention pooling; all selected in inner folds; AUROC over all 1,012 out-of-fold clips, mean of 3 seeds
- Readout files: `readouts/events_physion_depth/intphys/dinov3_vitl16_frame/`; `readouts/events_physion_depth/intphys/vjepa21_vitl/`; `readouts/events_physion_depth/intphys/qwen3vl_8b_vis/`; `readouts/events_physion_depth/intphys/vggt_1b_frame/`; `readouts/events_physion_depth/intphys/ltx25_22b/`; `readouts/events_physion_depth/intphys/cosmos25_2b/`
- Prediction output reference paths: `predictions/events_physion_depth/intphys/dinov3_vitl16_frame/`; `predictions/events_physion_depth/intphys/vjepa21_vitl/`; `predictions/events_physion_depth/intphys/qwen3vl_8b_vis/`; `predictions/events_physion_depth/intphys/vggt_1b_frame/`; `predictions/events_physion_depth/intphys/ltx25_22b/`; `predictions/events_physion_depth/intphys/cosmos25_2b/`
- Code: `code/events_physion_depth/intphys/run_readout_v3.py`

### Figure 7

- TeX source: `appendix/f_results_3.tex`; rows: 1 (exact 1).
- IntPhys2 PCA figures (Figures 7-10); the plotting data and a reconstructed plotting script are in `code/events_physion_depth/figures/`.
- Original run directories: `temporal_and_shape_controls/results/IntPhys2_PCA特征数据 (pca_tsne.npz, coordinates mean_qc)`
- Model configurations: figure layer = modal LSE-selected layer per model (DINOv3 L18 = layer_index 17
- Data splits: IntPhys2 Main 1,012 clips; PCA fitted on all clips; panel shows the clips of this law
- Readouts: none (descriptive PCA of time-averaged, quadruplet-centred, z-scored features)
- Readout files: -
- Prediction output reference paths: `predictions/events_physion_depth/intphys2_pca_features/`; `predictions/events_physion_depth/intphys2_pca_features/labels.csv`
- Code: `code/events_physion_depth/figures/plot_intphys2_pca.py`; `code/events_physion_depth/figures/figure07_intphys2_pca_permanence_data.csv`; `code/events_physion_depth/intphys_pca/build_pca_data.py`

### Figure 8

- TeX source: `appendix/f_results_3.tex`; rows: 1 (exact 1).
- Original run directories: `temporal_and_shape_controls/results/IntPhys2_PCA特征数据 (pca_tsne.npz, coordinates mean_qc)`
- Model configurations: figure layer = modal LSE-selected layer per model (DINOv3 L18 = layer_index 17
- Data splits: IntPhys2 Main 1,012 clips; PCA fitted on all clips; panel shows the clips of this law
- Readouts: none (descriptive PCA of time-averaged, quadruplet-centred, z-scored features)
- Readout files: -
- Prediction output reference paths: `predictions/events_physion_depth/intphys2_pca_features/`; `predictions/events_physion_depth/intphys2_pca_features/labels.csv`
- Code: `code/events_physion_depth/figures/plot_intphys2_pca.py`; `code/events_physion_depth/figures/figure08_intphys2_pca_immutability_data.csv`; `code/events_physion_depth/intphys_pca/build_pca_data.py`

### Figure 9

- TeX source: `appendix/f_results_3.tex`; rows: 1 (exact 1).
- Original run directories: `temporal_and_shape_controls/results/IntPhys2_PCA特征数据 (pca_tsne.npz, coordinates mean_qc)`
- Model configurations: figure layer = modal LSE-selected layer per model (DINOv3 L18 = layer_index 17
- Data splits: IntPhys2 Main 1,012 clips; PCA fitted on all clips; panel shows the clips of this law
- Readouts: none (descriptive PCA of time-averaged, quadruplet-centred, z-scored features)
- Readout files: -
- Prediction output reference paths: `predictions/events_physion_depth/intphys2_pca_features/`; `predictions/events_physion_depth/intphys2_pca_features/labels.csv`
- Code: `code/events_physion_depth/figures/plot_intphys2_pca.py`; `code/events_physion_depth/figures/figure09_intphys2_pca_continuity_data.csv`; `code/events_physion_depth/intphys_pca/build_pca_data.py`

### Figure 10

- TeX source: `appendix/f_results_3.tex`; rows: 1 (exact 1).
- Original run directories: `temporal_and_shape_controls/results/IntPhys2_PCA特征数据 (pca_tsne.npz, coordinates mean_qc)`
- Model configurations: figure layer = modal LSE-selected layer per model (DINOv3 L18 = layer_index 17
- Data splits: IntPhys2 Main 1,012 clips; PCA fitted on all clips; panel shows the clips of this law
- Readouts: none (descriptive PCA of time-averaged, quadruplet-centred, z-scored features)
- Readout files: -
- Prediction output reference paths: `predictions/events_physion_depth/intphys2_pca_features/`; `predictions/events_physion_depth/intphys2_pca_features/labels.csv`
- Code: `code/events_physion_depth/figures/plot_intphys2_pca.py`; `code/events_physion_depth/figures/figure10_intphys2_pca_solidity_data.csv`; `code/events_physion_depth/intphys_pca/build_pca_data.py`

### Table 19

- TeX source: `appendix/tables/F.11.tex`; rows: 648 (exact 648).
- Fixed readouts and condition-specific Refit readouts are released separately (`readouts/observation_controls/.../fixed/` and `.../refit/<condition>/`). For DINOv3 ViT-L/16 and VGGT-1B (per-frame encoders, time-averaged) the shuffled and reversed conditions equal the original by construction.
- Original run directories: `temporal_and_shape_controls/results/genesis_时序/cells.csv`; `reverse_view_and_material_controls/results/genesis_倒放与机位/cells.csv`; `temporal_and_shape_controls/results/genesis_新形状/cells.csv`; `genesis_material_readouts/results/genesis_材质/cells.csv`
- Model configurations: DINOv3 ViT-L/16; V-JEPA 2.1 ViT-L; Qwen3-VL-8B vision tower (pre-merger); VGGT-1B; LTX-2.5 (noise level t671); Cosmos-Predict2.5-2B post-trained (noise level t671)
- Data splits: Genesis main set, friction batch (128 videos, 32 groups); grouped splits seeds 91801/91802/91803 (train/val/test ~1/2, 1/4, 1/4 of groups); test split; mean of 3 splits; Genesis main set, constant-velocity batch (192 videos, 48 groups); grouped splits seeds 91801/91802/91803 (train/val/test ~1/2, 1/4, 1/4 of groups); test split; mean of 3 splits; Genesis main set, mass batch (100 videos, 25 groups); grouped splits seeds 91801/91802/91803 (train/val/test ~1/2, 1/4, 1/4 of groups); test split; mean of 3 splits; Genesis synthetic materials, original-shape design; synthetic-material design (288 videos, 48 groups); grouped splits seeds 91801/91802/91803 (train/val/test ~1/2, 1/4, 1/4 of groups); test split; mean of 3 splits; Genesis main set re-rendered yaw35 camera, friction batch (128 videos, 32 groups); grouped splits seeds 91801/91802/91803 (train/val/test ~1/2, 1/4, 1/4 of groups); test split; mean of 3 splits; and 14 more
- Readouts: MLP (standardise -> PCA16 -> 16-128-out, wd/epochs selected on validation); Fixed: head trained on the original condition, applied unchanged; MLP (standardise -> PCA16 -> 16-128-out, wd/epochs selected on validation); Refit: retrained and layer reselected on this condition
- Readout files: `readouts/observation_controls/genesis_regression/fixed/`; `readouts/observation_controls/genesis_regression/refit/`; `readouts/observation_controls/genesis_material/fixed/`; `readouts/observation_controls/genesis_material/refit/`
- Prediction output reference paths: `predictions/observation_controls/genesis_regression_predictions.csv.gz`; `predictions/observation_controls/genesis_material_predictions.csv.gz`
- Code: `code/observation_controls/project/temporal_and_shape_controls/`; `code/observation_controls/project/genesis_material_readouts/`; `code/observation_controls/project/reverse_view_and_material_controls/`

### Table 20

- TeX source: `appendix/tables/F.12.tex`; rows: 48 (rounding 48).
- Final-block features (not validation-selected layers). LTX-2.5 mass and material cells come from the full-PACO supplementary run.
- Original run directories: `paper_runs_20261106_layerwise/results/genesis_friction/dinov3_vitl16`; `paper_runs_20261106_layerwise/results/genesis_friction/vjepa21_vitl`; `paper_runs_20261106_layerwise/results/genesis_friction/qwen3vl_8b_vis`; `paper_runs_20261106_layerwise/results/genesis_friction/ltx25_22b`; `paper_runs_20261106_layerwise/results/genesis_friction/vggt_1b`; `paper_runs_20261106_layerwise/results/genesis_friction/cosmos25_2b`; `paper_runs_20261106_layerwise/results/abo_mass/dinov3_vitl16`; `paper_runs_20261106_layerwise/results/paco_material/dinov3_vitl16`; and 11 more
- Model configurations: dinov3_vitl16; vjepa21_vitl; qwen3vl_8b_vis; vggt_1b; cosmos25_2b; ltx25_22b; dinov3_vitl16 L24; vjepa21_vitl L24; qwen3vl_8b_vis L27; vggt_1b L24; and 4 more
- Data splits: Genesis friction set, test R2 mean of 3 grouped splits (seeds 91801-91803; 32 test videos each); ABO random split test; PACO seen-material test; ABO mass: 2,049 images, train 1,627 / validation 206 / random-split test 216; held-out categories = 49 leave-one-category-out folds (2,045 images); same samples as DINOv3/MAE; PACO common instance set (40,561 instances = 41,249 - 688 shared exclusions; pooling fallback for instances without a >=50%-covered cell); seen-material test 13,893 pairs; held-out material test 3 folds 11,658 pairs; identical pairs to DINOv3/MAE
- Readouts: ridge; mlp; MLP (3-seed ensemble); LDA (R3); and 5 more
- Readout files: `readouts/visual_properties_layers_scale/layerwise/dinov3_vitl16/`; `readouts/visual_properties_layers_scale/genesis_friction/dinov3_vitl16/`; `readouts/visual_properties_layers_scale/layerwise/vjepa21_vitl/`; `readouts/visual_properties_layers_scale/genesis_friction/vjepa21_vitl/`; `readouts/visual_properties_layers_scale/layerwise/qwen3vl_8b_vis/`; `readouts/visual_properties_layers_scale/genesis_friction/qwen3vl_8b_vis/`; and 9 more
- Prediction output reference paths: `predictions/visual_properties_layers_scale/layerwise/dinov3_vitl16/`; `predictions/visual_properties_layers_scale/genesis_friction/dinov3_vitl16/`; `predictions/visual_properties_layers_scale/layerwise/vjepa21_vitl/`; `predictions/visual_properties_layers_scale/genesis_friction/vjepa21_vitl/`; `predictions/visual_properties_layers_scale/layerwise/qwen3vl_8b_vis/`; `predictions/visual_properties_layers_scale/genesis_friction/qwen3vl_8b_vis/`; and 9 more
- Code: `code/visual_properties_layers_scale/layerwise/genesis_friction/`; `code/visual_properties_layers_scale/layerwise/image_properties/`; `paco_material_abo_mass/code/tasks/21_ltx25_ro_lw_mass_ridge.sh`; `paco_material_abo_mass/code/tasks/21_ltx25_mlp_lw_mass_id_g5.sh`; `paco_material_abo_mass/code/tasks/20_ltx25_ro_v2f_paco_full.sh`; `paco_material_abo_mass/code/tasks/21_ltx25_mlp_v2f_paco_full.sh`

### Figure 11

- TeX source: `appendix/f_results_5.tex (figures/figure_model_size_full.pdf)`; rows: 72 (rounding 72).
- Original run directories: `temporal_and_shape_controls/results (DINOv3 size, ABO mass)`; `paper_runs_20261106_layerwise/results/genesis_friction/dinov3_vits16`; `paper_runs_20261106_layerwise/results/genesis_friction/dinov3_vitb16`; `paper_runs_20261106_layerwise/results/genesis_friction/dinov3_vitl16`; `paper_runs_20261106_layerwise/results/genesis_friction/dinov3_vith16plus`; `paper_runs_20261106_layerwise/results/genesis_friction/dinov3_vit7b16`; `paper_runs_20261106_layerwise/results/genesis_friction/vjepa21_vitb`; `paper_runs_20261106_layerwise/results/genesis_friction/vjepa21_vitl`; and 35 more
- Model configurations: dinov3_vits16; dinov3_vitb16; dinov3_vith16plus; dinov3_vit7b16; dinov3_vitl16; vjepa21_vitb; vjepa21_vitl; vjepa21_vitg; vjepa21_vitG; dinov3_vitl16 L24; and 9 more
- Data splits: -
- Readouts: linear; mlp
- Readout files: `readouts/visual_properties_layers_scale/layerwise/vjepa21_vitl/`; `readouts/visual_properties_layers_scale/genesis_friction/dinov3_vits16/`; `readouts/visual_properties_layers_scale/genesis_friction/dinov3_vitb16/`; `readouts/visual_properties_layers_scale/genesis_friction/dinov3_vitl16/`; `readouts/visual_properties_layers_scale/genesis_friction/dinov3_vith16plus/`; `readouts/visual_properties_layers_scale/genesis_friction/dinov3_vit7b16/`; and 20 more
- Prediction output reference paths: `predictions/visual_properties_layers_scale/layerwise/vjepa21_vitl/`; `predictions/visual_properties_layers_scale/genesis_friction/dinov3_vits16/`; `predictions/visual_properties_layers_scale/genesis_friction/dinov3_vitb16/`; `predictions/visual_properties_layers_scale/genesis_friction/dinov3_vitl16/`; `predictions/visual_properties_layers_scale/genesis_friction/dinov3_vith16plus/`; `predictions/visual_properties_layers_scale/genesis_friction/dinov3_vit7b16/`; and 21 more
- Code: `code/visual_properties_layers_scale/layerwise/genesis_friction/`; `code/visual_properties_layers_scale/probe_repo/scripts/`; `code/visual_properties_layers_scale/single_image_video_encoders/`; `code/visual_properties_layers_scale/layerwise/image_properties/`; `code/visual_properties_layers_scale/dinov3_scale/`; `code/visual_properties_layers_scale/material_mlp_lastlayer/`

### Table 21

- TeX source: `appendix/tables/F.13.tex`; rows: 810 (exact 810).
- Deletion and exchange with fixed future readouts; editors (LEACE erasers, PCA16 coordinates) in `editors/pooled_leace/`, fixed future and context heads in `readouts/interventions_editors/`.
- Original run directories: `perm_global.json)`; `x2_mean.csv`; `temporal_and_shape_controls/results/删除交换_全空间随机对照/删除_三种子均值表.csv (window=old_window_savedz, kind=random_full, alpha=1)`; `per seed temporal_and_shape_controls/R/res/x2r/old_window_savedz/<model>/<cell>/summary.json`; `baseline_runs/results/X2/main/dinov3_vitl16/mass_<seed>_future_displacement/summary.json (`; `baseline_runs/results/X2/main/dinov3_vitl16/friction_<seed>_future_displacement/summary.json (`; `baseline_runs/results/X2/main/vjepa21_vitl/mass_<seed>_future_displacement/summary.json (`; `baseline_runs/results/X2/main/vjepa21_vitl/friction_<seed>_future_displacement/summary.json (`; and 20 more
- Model configurations: DINOv3 ViT-L/16, pooled features of the fixed-head layer, edits in the PCA16 space of the fixed future head; V-JEPA 2.1 ViT-L, pooled features of the fixed-head layer, edits in the PCA16 space of the fixed future head; Qwen3-VL-8B (visual), pooled features of the fixed-head layer, edits in the PCA16 space of the fixed future head; LTX-2.5, pooled features of the fixed-head layer, edits in the PCA16 space of the fixed future head; VGGT-1B, pooled features of the fixed-head layer, edits in the PCA16 space of the fixed future head; Cosmos-Predict2.5-2B (post-trained), pooled features of the fixed-head layer, edits in the PCA16 space of the fixed future head
- Data splits: Genesis main set, scene mass; test split of 3 grouped partitions (seeds 91801-91803); LEACE/heads fitted on train+val; Genesis main set, scene friction; test split of 3 grouped partitions (seeds 91801-91803); LEACE/heads fitted on train+val; Genesis main set, scene rotation; test split of 3 grouped partitions (seeds 91801-91803); LEACE/heads fitted on train+val
- Readouts: fixed future head (PCA16 + ridge); fixed context ridge heads (PCA16) of the edited / non-target variable
- Readout files: `readouts/interventions_editors/fixed_future_heads/dinov3_vitl16/`; `readouts/interventions_editors/fixed_future_heads/vjepa21_vitl/`; `readouts/interventions_editors/fixed_future_heads/qwen3vl_8b_vis/`; `readouts/interventions_editors/fixed_future_heads/ltx25_22b/`; `readouts/interventions_editors/fixed_future_heads/vggt_1b/`; `readouts/interventions_editors/fixed_future_heads/cosmos25_2b/`; and 6 more
- Prediction output reference paths: `predictions/interventions_editors/pooled/main/`
- Code: `code/interventions_editors/pooled/edits/`; `replay/interventions_editors/replay_pooled_level1.py`

### Table 22

- TeX source: `appendix/tables/F.14.tex`; rows: 100 (exact 100).
- Native V-JEPA 2.1-L predictor interventions; object / background token maps in `editors/native_vjepa21/`.
- Original run directories: `baseline_runs/results/P0-7 (edits_main/<scene>_<seed>/<var>/preds.npz, summary.json`; `expB_seedmean.csv weights=main`; `heads/`; `heads/leace/main_clsleace)`; `baseline_runs/results/P0-7 (edits_main/friction_p14_<seed>/<var>`; `expB_seedmean.csv scene=friction_p14 weights=main)`
- Model configurations: V-JEPA 2.1 ViT-L native encoder + frozen native predictor
- Data splits: Genesis main set, rotation task; test split of 3 grouped partitions, 48 test videos each; Genesis main set, friction task; test split of 3 grouped partitions (seeds 91801-91803), 32 test videos each; Genesis decorrelated supplement, friction subset; test split of 3 grouped partitions, 40 test videos each
- Readouts: fixed future head future__future_displacement; fixed future head future__future_angle; fixed context head ctx__end_position_y; fixed context head ctx__friction_mu; and 4 more
- Readout files: `readouts/interventions_editors/native_vjepa21/heads/`
- Prediction output reference paths: `predictions/interventions_editors/native/runs/`
- Code: `code/interventions_editors/native/edit.py`; `code/interventions_editors/native/summarize.py`; `replay/interventions_editors/native/replay_native_level1.py`

### Table 23

- TeX source: `appendix/tables/F.15.tex`; rows: 15 (exact 15).
- Original run directories: `release_geometry_seg/runs/R4/out`
- Model configurations: Video Depth Anything-B (official, commit 4f5ae23, HF 7231d0c), 518 short side, fp16 autocast
- Data splits: Bonn RGB-D 5 sequences, frames 30-139; Bonn RGB-D 5 sequences, all frames; TUM RGB-D fr3 dynamic 4 sequences, all frames
- Readouts: no trained readout; one disparity-space affine alignment per sequence fitted on all scored frames
- Readout files: `predictions/events_physion_depth/depth/vda_native_out/`
- Prediction output reference paths: `predictions/events_physion_depth/depth/vda_native_out/`
- Code: `code/events_physion_depth/depth/vn_infer.py`; `code/events_physion_depth/depth/vn_eval.py`; `code/events_physion_depth/depth/vn_aggregate_core.py`

### Text: Section 4

- TeX source: `sections/4_results.tex`; rows: 16 (exact 11, rounding 5).
- Original run directories: `as Table 3/14`; `baseline_runs/results/X2/x2_mean.csv`; `temporal_and_shape_controls/results/删除交换_全空间随机对照`; `baseline_runs/results/P0-7 (edits_main/<scene>_<seed>/<var>/preds.npz, summary.json`; `expB_seedmean.csv weights=main`; `heads/`; `heads/leace/main_clsleace)`; `paper_runs_20261112_full_paco/results/ltx25_22b/v2f_paco_full`
- Model configurations: -; 6 models, pooled edits; V-JEPA 2.1 ViT-L native encoder + frozen native predictor; LTX-2.5 22B video branch (bf16), single frame, input 512 (16x16 cells), empty text, noise seeds 1000-1003
- Data splits: Genesis main set, 3 grouped partitions (seeds 91801/91802/91803; train/val/test 622/306/404, 622/314/396, 606/322/404); test rows only; Genesis main set, 48 eligible combinations; Genesis main set, friction task; test split of 3 grouped partitions (seeds 91801-91803), 32 test videos each; PACO common instance set (40,561 instances = 41,249 - 688 shared exclusions; pooling fallback for instances without a >=50%-covered cell); seen-material test 13,893 pairs; held-out material test 3 folds 11,658 pairs; identical pairs to DINOv3/MAE
- Readouts: -; fixed future head; fixed future head future__future_displacement; PCA64 + LDA + cosine
- Readout files: `readouts/interventions_editors/fixed_future_heads/`; `readouts/interventions_editors/native_vjepa21/heads/`; `paco_material_abo_mass/readouts/ltx25/paco_unified/heads/`
- Prediction output reference paths: `code/interventions_editors/figures/figure6ab_data.csv`; `predictions/interventions_editors/native/runs/`; `paco_material_abo_mass/predictions/ltx25/paco_unified/predictions.parquet`
- Code: `replay/genesis_states_dynamics/replay_level1.py`; `code/interventions_editors/figures/make_figure6ab_data.py`; `replay/interventions_editors/native/replay_native_level1.py`; `paco_material_abo_mass/code/tasks/20_ltx25_ro_v2f_paco_full.sh`

### Text: Section 4 (Mass and Material from Vision)

- TeX source: `sections/4_results.tex`; rows: 1 (rounding 1).
- Original run directories: `see Table 2 rows`
- Model configurations: -
- Data splits: -
- Readouts: ridge / LDA
- Readout files: -
- Prediction output reference paths: -
- Code: `code/visual_properties_layers_scale/tables/table2_derived.py`

### Text: Section 4 (Material from Touch and Sound)

- TeX source: `sections/4_results.tex`; rows: 6 (rounding 4, exact 2).
- Original run directories: `same as Table 4 / Table 12 rows`
- Model configurations: -
- Data splits: -
- Readouts: -
- Readout files: -
- Prediction output reference paths: -
- Code: `replay/audio_tactile/replay_level1.py`

### Text: Section 4 (Physical Consistency and Interaction)

- TeX source: `sections/4_results.tex`; rows: 3 (exact 3).
- Original run directories: `see Table 5 rows`
- Model configurations: -
- Data splits: -
- Readouts: -
- Readout files: -
- Prediction output reference paths: -
- Code: `replay/events_physion_depth/replay_intphys.py`; `replay/events_physion_depth/replay_ssv2.py`

### Text: Section 4 (Physical States and Dynamical Factors)

- TeX source: `sections/4_results.tex`; rows: 1 (exact 1).
- Original run directories: `as Table 3/14`
- Model configurations: -
- Data splits: Genesis main set, 3 grouped partitions (seeds 91801/91802/91803; train/val/test 622/306/404, 622/314/396, 606/322/404); test rows only
- Readouts: -
- Readout files: -
- Prediction output reference paths: -
- Code: `replay/genesis_states_dynamics/replay_level1.py`

### Text: Section 4 (Probing techniques)

- TeX source: `sections/4_results.tex`; rows: 1 (rounding 1).
- Original run directories: `paper_runs_20261106_layerwise/results`
- Model configurations: final block, 6 models
- Data splits: -
- Readouts: linear vs MLP
- Readout files: `readouts/visual_properties_layers_scale/layerwise/`
- Prediction output reference paths: `predictions/visual_properties_layers_scale/layerwise/`
- Code: `code/visual_properties_layers_scale/figures/plot_figures.py`

### Text: Section 4 (Temporal Cues)

- TeX source: `sections/4_results.tex`; rows: 4 (exact 4).
- Original run directories: `see Table 19 rows`
- Model configurations: six control models, MLP, common validation-selected layer
- Data splits: see Table 19 rows
- Readouts: MLP readouts (Fixed/Refit)
- Readout files: `readouts/observation_controls/`
- Prediction output reference paths: `predictions/observation_controls/genesis_regression_predictions.csv.gz`
- Code: `replay/observation_controls/replay_level1.py`

### Text: Section 4 (Viewpoint, shape, and object identity)

- TeX source: `sections/4_results.tex`; rows: 4 (exact 4).
- Original run directories: `see Table 19 rows`
- Model configurations: six control models, MLP, common validation-selected layer
- Data splits: see Table 19 rows
- Readouts: MLP readouts (Fixed/Refit)
- Readout files: `readouts/observation_controls/`
- Prediction output reference paths: `predictions/observation_controls/genesis_regression_predictions.csv.gz`
- Code: `replay/observation_controls/replay_level1.py`

### Text: Appendix (Feature-Space Visualizations)

- TeX source: `appendix/f_results_3.tex`; rows: 6 (exact 6).
- Original run directories: `see Table 5 rows`; `temporal_and_shape_controls/results/IntPhys2_PCA特征数据/separation_check.csv`
- Model configurations: -
- Data splits: -
- Readouts: -
- Readout files: -
- Prediction output reference paths: -
- Code: `replay/events_physion_depth/replay_intphys_pca.py`; `replay/events_physion_depth/replay_intphys.py`; `replay/events_physion_depth/replay_ssv2.py`

### Text: Appendix (Physion++ mass)

- TeX source: `appendix/f_results_1.tex`; rows: 3 (exact 3).
- Original run directories: `release_video_encoders/code/exp_physionpp/results`
- Model configurations: as Table 9/16
- Data splits: official test clips
- Readouts: as Table 9/16
- Readout files: `readouts/events_physion_depth/physion/`
- Prediction output reference paths: `predictions/events_physion_depth/physion/`
- Code: `replay/events_physion_depth/physion/replay_physion_level1.py`

### Text: Appendix (Physion++ speed)

- TeX source: `appendix/f_results_2.tex`; rows: 2 (exact 2).
- Original run directories: `release_video_encoders/code/exp_physionpp/results`
- Model configurations: as Table 9/16
- Data splits: official test clips
- Readouts: as Table 9/16
- Readout files: `readouts/events_physion_depth/physion/`
- Prediction output reference paths: `predictions/events_physion_depth/physion/`
- Code: `replay/events_physion_depth/physion/replay_physion_level1.py`

### Text: Appendix (depth context and calibration)

- TeX source: `appendix/f_results_7.tex`; rows: 9 (exact 9).
- Original run directories: `release_geometry_seg/runs/R4/out`
- Model configurations: as Table 23
- Data splits: Bonn crop; Bonn full; TUM full
- Readouts: as Table 23
- Readout files: -
- Prediction output reference paths: `predictions/events_physion_depth/depth/vda_native_out/`
- Code: `replay/events_physion_depth/depth/replay_depth_level1.py`

### Text: Appendix C

- TeX source: `appendix/c_datasets.tex`; rows: 1 (exact 1).
- Original run directories: `paper_runs_20261112_full_paco/results (dataset/, fallback/, lists/)`
- Model configurations: -
- Data splits: PACO common instance set (40,561 instances = 41,249 - 688 shared exclusions; pooling fallback for instances without a >=50%-covered cell); seen-material test 13,893 pairs; held-out material test 3 folds 11,658 pairs; identical pairs to DINOv3/MAE
- Readouts: -
- Readout files: -
- Prediction output reference paths: `paco_material_abo_mass/manifests/`
- Code: `paco_material_abo_mass/manifests/tools/fallback_cells.py`

### Text: Appendix C (Friction Trajectories)

- TeX source: `appendix/c_datasets.tex`; rows: 1 (exact 1).
- Original run directories: `Genesis main data package (locked manifest)`
- Model configurations: -
- Data splits: -
- Readouts: -
- Readout files: -
- Prediction output reference paths: -
- Code: `replay/genesis_states_dynamics/replay_level1.py`

### Text: Appendix C (Scenarios and Grouped Splits)

- TeX source: `appendix/c_datasets.tex`; rows: 1 (exact 1).
- Original run directories: `Genesis main data package (locked manifest)`
- Model configurations: -
- Data splits: -
- Readouts: -
- Readout files: -
- Prediction output reference paths: -
- Code: `replay/genesis_states_dynamics/replay_level1.py`

### Text: Appendix E

- TeX source: `appendix/e_implementation.tex`; rows: 1 (exact 1).
- Original run directories: `baseline_runs/results/X2/x2_mean.csv`; `temporal_and_shape_controls/results/删除交换_全空间随机对照`
- Model configurations: 6 models, pooled edits
- Data splits: Genesis main set, 48 eligible combinations
- Readouts: fixed future head
- Readout files: `readouts/interventions_editors/fixed_future_heads/`
- Prediction output reference paths: `editors/pooled_protocol.json`
- Code: `code/interventions_editors/pooled/edits/`

### Text: Appendix E (Synthetic Materials)

- TeX source: `appendix/e_implementation.tex`; rows: 2 (exact 2).
- Original run directories: `data packages (generation code under code/observation_controls/project/genesis_*_pack)`
- Model configurations: -
- Data splits: manifests/observation_controls/genesis_material_labels.csv
- Readouts: -
- Readout files: -
- Prediction output reference paths: -
- Code: `manifests/observation_controls/README.md`

### Text: Appendix E (Temporal Transformations)

- TeX source: `appendix/e_implementation.tex`; rows: 1 (exact 1).
- Original run directories: `data packages (generation code under code/observation_controls/project/genesis_*_pack)`
- Model configurations: -
- Data splits: manifests/observation_controls/condition_frame_indices.json (permutation of 16 two-frame blocks)
- Readouts: -
- Readout files: -
- Prediction output reference paths: -
- Code: `manifests/observation_controls/README.md`

### Text: Appendix E (Viewpoint and Shape Transfer)

- TeX source: `appendix/e_implementation.tex`; rows: 1 (exact 1).
- Original run directories: `data packages (generation code under code/observation_controls/project/genesis_*_pack)`
- Model configurations: -
- Data splits: manifests/observation_controls/genesis_new_shapes_labels_w32.csv
- Readouts: -
- Readout files: -
- Prediction output reference paths: -
- Code: `manifests/observation_controls/README.md`

### Text: Appendix F

- TeX source: `appendix/f_results_6.tex`; rows: 11 (exact 9, rounding 2).
- Original run directories: `baseline_runs/results/P0-7 (edits_main/<scene>_<seed>/<var>/preds.npz, summary.json`; `expB_seedmean.csv weights=main`; `heads/`; `heads/leace/main_clsleace)`; `baseline_runs/results/X2/x2_mean.csv`; `temporal_and_shape_controls/results/删除交换_全空间随机对照`; `baseline_runs/results/P0-7 (edits_main/friction_p14_<seed>/<var>`; `expB_seedmean.csv scene=friction_p14 weights=main)`
- Model configurations: V-JEPA 2.1 ViT-L native encoder + frozen native predictor; 6 models, pooled edits
- Data splits: Genesis main set, friction task; test split of 3 grouped partitions (seeds 91801-91803), 32 test videos each; Genesis main set, 48 eligible combinations; Genesis decorrelated supplement, friction subset; test split of 3 grouped partitions, 40 test videos each; Genesis main set, rotation task; test split of 3 grouped partitions, 48 test videos each
- Readouts: fixed future head future__future_displacement; fixed future head; fixed context head ctx__future_displacement; fixed context head ctx__future_angle; and 2 more
- Readout files: `readouts/interventions_editors/native_vjepa21/heads/`; `readouts/interventions_editors/fixed_future_heads/`
- Prediction output reference paths: `predictions/interventions_editors/native/runs/`; `code/interventions_editors/figures/figure6ab_data.csv`
- Code: `replay/interventions_editors/native/replay_native_level1.py`; `code/interventions_editors/figures/make_figure6ab_data.py`

### Text: Appendix F.2 (direction paragraph)

- TeX source: `appendix/f_results_2.tex`; rows: 1 (rounding 1).
- Original run directories: `as Table 15`
- Model configurations: -
- Data splits: -
- Readouts: -
- Readout files: -
- Prediction output reference paths: -
- Code: `replay/genesis_states_dynamics/replay_level1.py`

### Text: Appendix Observation Controls (Temporal Cues)

- TeX source: `appendix/f_results_4.tex`; rows: 2 (exact 2).
- Original run directories: `see Table 19 rows`
- Model configurations: six control models, MLP, common validation-selected layer
- Data splits: see Table 19 rows
- Readouts: MLP readouts (Fixed/Refit)
- Readout files: `readouts/observation_controls/`
- Prediction output reference paths: `predictions/observation_controls/genesis_regression_predictions.csv.gz`
- Code: `replay/observation_controls/replay_level1.py`

### Text: Appendix Observation Controls (Viewpoint and Shape)

- TeX source: `appendix/f_results_4.tex`; rows: 2 (exact 2).
- Original run directories: `see Table 19 rows`
- Model configurations: six control models, MLP, common validation-selected layer
- Data splits: see Table 19 rows
- Readouts: MLP readouts (Fixed/Refit)
- Readout files: `readouts/observation_controls/`
- Prediction output reference paths: `predictions/observation_controls/genesis_regression_predictions.csv.gz`
- Code: `replay/observation_controls/replay_level1.py`

## Known discrepancies in the original experiment-to-paper checks

The following differences were recorded when comparing the paper with the original run outputs. They are preserved in
the `notes` column of the affected rows.

1. **Figure 2(b) and Figure 3: LTX-2.5 material values use the earlier instance set.** The LTX-2.5 point in Figure 2(b) is
   plotted at (0.540, 0.638), which equals the final-block LDA / MLP seen-material balanced accuracies of the earlier layer-wise
   run on a smaller PACO instance set (31,274 instances; 0.5396 / 0.6374). Table 20 and Table 2 print the values of the full
   instance set (40,561 instances): 0.533 / 0.622. The correlation printed in Figure 2(b) (r = 0.895) lies between the two
   versions (0.896 with the earlier point, 0.894 with the full-set point); the rank correlation is 0.94 in both cases. The two
   LTX-2.5 material curves in Figure 3 match the earlier layer-wise run point by point; the full-set per-layer values differ by up
   to 0.014 (LDA) and 0.020 (MLP). The earlier-run prediction layout is
   `predictions/visual_properties_layers_scale/layerwise/ltx25_22b/`; the corresponding readout path is
   `readouts/visual_properties_layers_scale/layerwise/ltx25_22b/`. Full-set per-layer output reference paths are
   `paco_material_abo_mass/predictions/ltx25/paco_layerwise/` and `paco_layerwise_mlp/`. The LTX-2.5 mass values are identical in both runs.
2. **Table 2: layer selection of the LTX-2.5 row differs from the other layer-wise models.** The LTX-2.5 row uses the
   candidate-layer evaluation (mass: layer 29, noise level 0.420, 1.213 / 1.942; material: layer 48, 0.533 / 0.522), whereas
   DINOv3, V-JEPA 2.1, Qwen3-VL, VGGT and Cosmos use the layer selected on the validation split among all layers. With
   validation selection over all layers, LTX-2.5 obtains 1.191 / 1.832 for mass (layer 30) and 0.552 / 0.518 for material
   (layer 46). These values were recorded in the supplementary runs, with output reference paths `paco_material_abo_mass/summaries/ltx25/` and
   `paco_material_abo_mass/predictions/ltx25/{abo_mass_layerwise,paco_layerwise}/`.
3. **Table 2: LTX-2.5 material Retained ratio 0.67.** The retained ratio is the held-out-material gain over chance divided by the
   seen-material gain over chance. Computed from the printed three-decimal scores it is (0.522 - 0.5) / (0.533 - 0.5) = 0.67;
   computed from the unrounded scores (0.521521, 0.533201) it is 0.648. All other Retained values agree under both
   computations, except two mass bars (SAM3 0.964 vs 0.963, VideoMAEv2 0.875 vs 0.874) whose drawn lengths differ by 0.001.
4. **Figure 5: three annotations differ in the last digit.** Qwen3-VL first-frame friction fixed-readout loss 21.6853 is printed
   as 21.68 (rounds to 21.69); LTX-2.5 last-frame mass 1.4147 is printed as 1.42 (rounds to 1.41); Cosmos first-frame mean speed
   11.9347 is printed as 11.94 (rounds to 11.93). The other 45 annotations are exact. The original plotting script was not found.
5. **Rounded wording in the text (four places, interventions).** "At least 64%" of the oracle drop for parameter and speed
   deletion (smallest value 0.649); native friction deletion lowers future-displacement R2 "from 0.97 to 0.79" (0.970 to 0.794);
   "0.92 and 1.00 of the oracle drop" (0.923, 0.995); exchanges "reach 1.08 and 1.09 of the oracle slope" (1.076, 1.091).
   These are rounded statements of the Table 22 / Table 21 values and are marked `rounding`.
6. **WoW-1 conditioning latent.** The appendix describes the conditioning latent of WoW-1 as the encoding of an all-black video.
   The released code encodes an all-zero video in the [-1, 1] pixel range, i.e. a mid-gray video, which is the same padding as the
   official Wan image-to-video pipeline.
