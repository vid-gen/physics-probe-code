# code/events_physion_depth

Source code for physical-event judgments and future states (Table 5), Physion++ (Tables 9, 15),
IntPhys2 temporal readouts (Table 17), IntPhys2 PCA figures (Figures 7-10) and native depth (Table 22).
Full commands, environments and seeds: `RUN_COMMANDS.md`.

| folder | content |
|---|---|
| `intphys/` | IntPhys v3 readout: `run_readout_v3.py` (named file; archived copy of the readout wrapper), `common.py`, `runner_common.py`, `lazy_store.py`, `summarize_intphys.py`, `load_head.py`; frozen readout package `lib/mass_probe/intphys/readout_v3/` and its imports (`lib/mass_probe/{intphys,evaluation,material_pair}`); feature-extraction drivers `extract_*.py`, `extractors/`, `randinit.py` |
| `ssv2/` | SSv2 collision readout `readout/readout_ssv2.py` (named file; numerics unchanged) with `features.py`, `heads.py`, `numerics.py`; wrapper `run_readout.py`; extraction (`extract/`, `wrappers_venc/`, `wrappers_frame_gen/`); data preparation `data_prep/` |
| `intphys_pca/` | pooling and PCA / t-SNE construction of the IntPhys2 figure data (`pool_intphys.py`, `build_pca_data.py`), earlier figure script |
| `figures/` | plotting data `figureNN_intphys2_pca_<law>_data.csv` for Figures 7-10 and the **reconstructed plotting script** `plot_intphys2_pca.py` (the original paper plotting script was not found; this script redraws the panels from the released data, styling approximate); example output in `figures/reconstructed/` |
| `physion/` | Physion++ extraction, ridge readouts, controls (see `physion/README.md`) |
| `depth/` | native Video Depth Anything-B inference and evaluation (see `depth/README.md`) |
| `venc/` | video-encoder wrappers (V-JEPA 2/2.1, VideoMAEv2, VideoPrism, Qwen3-VL) used by Physion++, SSv2 and IntPhys extraction |

Notes
- Genesis future-state readouts (Table 5, Disp./Ang./Rot.) are released with the intervention material:
  `readouts/interventions_editors/fixed_future_heads/` (training code in `code/interventions_editors`, `code/genesis_states_dynamics`).
- Paths are parameterized by `DATA_ROOT`, `MODEL_ROOT`, `OUTPUT_ROOT` (and `PROBE_REPO`, `PROJECT_ROOT`, `VGGT_SRC` for extraction).
- Some code-level version tags (for example `adapter_version="T04-v1"`, `"venc-intphys-E-I-v1"`) are kept verbatim because they
  enter the feature protocol hashes checked by the readouts.
