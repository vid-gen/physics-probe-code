# code/genesis_states_dynamics

Code that produced the Genesis physical-state and dynamical-parameter results (Tables 3, 8, 14, 15).
Full commands, environments and path variables: `RUN_COMMANDS.md`.

| folder | content |
|---|---|
| `data_generation/` | Code of the original Genesis data package (folder names kept): trajectory plan, Genesis simulation/rendering, labels, visibility repair (`physics_clearcontrast_20260918/`), held-out-direction trajectories (`physics_direction_freshholdout_20260918/`, uses `genesis_physics_probe_20260828/scripts/experiment_20260910_native.py`), and the shared readout math used by every Genesis readout (`physics_clearcontrast_20260918/readouts.py`, `probe_math.py`; `physics_allmodels_32x384_20260923/` sampling/pooling protocol and MLP helpers). |
| `first_round_pipeline/` | First-round extraction + readout pipeline for WoW-1, Cosmos-Predict2.5-2B, MiniMax-H3, VGGT-1B, SAM3, MoGe-2, DINOv3 (`src/mass_probe/genesis/` shared manifest/pooling/store/readout bridge; `scripts/genesis/{wan_wow,cosmos,image_encoders}/`, `scripts/minimax_h3/` extraction; `scripts/genesis/er_readout.py` readout). Only the modules imported by these entry points are included. |
| `video_encoder_pipeline/` | Extraction (`exp_genesis/extract/`, `venc/`) and GPU fp64 readout port (`exp_genesis/readout/`) used for V-JEPA 2 ViT-g, VideoMAEv2 ViT-g and Qwen3-VL-8B (also used by the six-model re-extraction for V-JEPA 2.1 ViT-L and Qwen3-VL). |
| `rerun_pipeline/` | Six-model re-extraction and readout used for Table 15 (`extract_c/`, `readout/`) and the group-bootstrap CI script `analysis/p15_ci.py`. |
| `release_tools/` | Scripts that exported the released manifests from the original data package. |

Notes
* No figure is owned by this area (Tables 3, 8, 14, 15 only), so there is no plotting script.
* Third-party model code (VGGT, MoGe, SAM3, Cosmos, Wan/WoW, MiniMax-H3 diffusers, V-JEPA, VideoMAEv2, Qwen3-VL) is not included; see `MODEL_SOURCES.*` at the release root for official repositories and revisions.
* Paths were parameterized (`DATA_ROOT`, `OUTPUT_ROOT`, `MODEL_ROOT`, `CODE_ROOT`); internal run labels in identifiers were replaced by neutral names (e.g. pid/log names). Docstrings written in Chinese were replaced by a placeholder; logic is unchanged.
* `readout_bridge.py` / `pkgbridge.py` keep a guard that refuses to write to paths of the original generation machine; that machine's home prefix was anonymized to `/home/<original_user>`.
