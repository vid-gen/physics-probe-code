# Code layout: visual object properties, readout type, layer-wise probes, model scale

Source `env.sh` first (it defines VPLS_CODE, PROBE_REPO, DATA_ROOT, MODEL_ROOT, OUTPUT_ROOT, CANON_ROOT, GENESIS_CODE, VGGT_SRC).
Full commands per paper item: `RUN_COMMANDS.md`. Figures and tables (reconstructed plotting scripts) are in `figures/` and `tables/`.

| directory | contents |
|---|---|
| `probe_repo/src/mass_probe/` | shared probing library: v2_fair single-image protocol (`v2_fair/common.py`, model adapters in `v2_fair/models/`, readouts in `v2_fair/readout/`: ridge for ABO mass, paired LDA/cosine/logistic for ABO/PACO material, bootstrap CIs, head saving), manifests (`data/`, `material_pair/`), probes, Genesis store helpers (`genesis/`) |
| `probe_repo/scripts/` | manifest builders (06, 07, 23, 24), `v2_fair/00_extract.py` (feature extraction), `v2_fair/e_r_run_readout.py` (readouts), `v2_fair/e_r_build_invalid_union.py` (optional material-mask diagnostic), LTX-2.5 / MiniMax-H3 cores (`h3_ltx25/`), single-frame driver for WoW-1 and Cosmos (`v2_fair_drivers/generative/`) |
| `probe_repo/venc_code/venc/` | video-encoder loaders (V-JEPA 2.1, VideoMAEv2, VideoPrism, Qwen3-VL vision tower) |
| `probe_repo/vda/` | Video Depth Anything-B wrapper (`vda_gs.py`), its v2_fair adapter (`gs_vda_v2f.py`) and readout wrapper; the official Video-Depth-Anything repository (commit 4f5ae23) is not shipped, set `VDA_REPO` |
| `probe_repo/env_setup/` | weight-file manifests used by the Genesis per-frame extractors |
| `single_image_video_encoders/` | single-image readouts of video encoders: v2_fair adapters (`v2f_models/`), extraction/readout wrappers, mass MLP and material MLP heads, CIs, summaries, queue runner |
| `layerwise/image_properties/` | every-layer ABO mass (ridge + MLP) and PACO material (LDA + MLP) probes |
| `layerwise/genesis_friction/` | every-layer Genesis mean-speed / friction readouts and the DINOv3 / V-JEPA 2.1 size series on Genesis (uses the Genesis readout core published under `code/genesis_states_dynamics/`, via `GENESIS_CODE`) |
| `dinov3_scale/` | DINOv3 S/B/L/H+/7B every-layer ABO mass (ridge + MLP), summary |
| `material_mlp_lastlayer/` | last-layer material MLP for image encoders incl. the DINOv3 size series on PACO |

Third-party code not shipped (see MODEL_SOURCES): VGGT (facebookresearch/vggt @ a288dd0, `VGGT_SRC`), Video-Depth-Anything
(@ 4f5ae23, `VDA_REPO`), MoGe (@ 74fbce0, under `$DATA_ROOT/cache/v2f_third_party/MoGe`), the vendored SiT/REPA sources used by the
`sit` adapter (`mass_probe/third_party/sit`, not needed for the paper rows of this area).

## Figures, tables and replay
* `figures/`: plotting data of Figures 2, 3, 4 and 11 and a **reconstructed plotting script** (`plot_figures.py`); the original plotting scripts were not recovered.
* `tables/`: Table 2 derived columns (Rank, Retained, bar lengths) from the displayed scores.
* Recomputation of every number from the released predictions: `replay/visual_properties_layers_scale/replay_level1.py`.
* Data manifests read by the probing library are in `probe_repo/data/manifests/` (same content as `paco_material_abo_mass/manifests/probe_repo_data/manifests/` for the shared files); canonical instance tables in `manifests/visual_properties_layers_scale/canon/`.
