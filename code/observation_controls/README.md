# Code: observation controls (Figure 5, Table 18, Sec. 4 "Temporal Cues" and "Viewpoint, shape, and object identity", Appendix F observation controls)

- `project/` - the code that produced the results, copied from the original run folders with the original layout (folder names
  translated to ASCII English). Only path parameterisation (`DATA_ROOT`, see RUN_COMMANDS.md) and sanitisation were applied; the logic is unchanged.
  - `temporal_and_shape_controls/temporal_controls/` - main set: Original, first frame, last frame, two-frame block shuffle (feature
    extraction with the 32/33-frame windows, window labels, readouts `readout/genesis_tc.py`, table `readout/summary_tc.py`).
  - `temporal_and_shape_controls/new_shapes/` - box / cylinder: mass-batch generation (`gen/`), labels, extraction, readouts `readout/q_shape_lw.py`.
  - `reverse_view_and_material_controls/reverse_viewpoint/` - reversal and the two new cameras (yaw 35 deg, elevation 15 deg): extraction, `readout/v_tc.py`, `readout/v_summary.py`.
  - `genesis_material_readouts/material_readout/` - six-class synthetic material under all nine observation conditions:
    extraction, `readout/m_tc.py` + `readout/m_cls.py` (classifier heads), baselines, summary.
  - shared dependencies imported by these scripts: `layerwise_readouts/layerwise_core/readout/lw_core.py` (layer-wise ridge + MLP),
    `baseline_runs/base_pipeline/` (feature stores, package bridge, GPU ridge, `venc_code/venc` video-encoder adapters for V-JEPA 2.1 and Qwen3-VL; upstream model repositories are not included), `dinov3/core/` (feature-extraction library
    `src/mass_probe` incl. the DINOv3 / VGGT / Cosmos / LTX-2.5 model wrappers, and the per-frame / Cosmos / LTX extractor cores; `scripts/h3_ltx25/ltx/empty_prompt_ctx_bf16.pt` is the cached empty-prompt context of LTX-2.5), and the readout modules of the Genesis base package
    (`genesis_controlled_pack/03_code_and_protocol/...`, `genesis_extension_pack/03_code_and_protocol/.../readout_runtime_v1`).
  - data generation of the three supplementary packages: `genesis_new_shapes_pack/03_code_and_protocol/` (+ `05_mass_batch_supplement/`),
    `genesis_extension_pack/03_code_and_protocol/camera_viewpoints/` (new cameras), `genesis_material_pack/03_code_and_protocol/`.
  - `*/bin/runner.py`, `*/queue/runner.conf`, `*/slurm/runner.slurm`: the job queue used to execute the task scripts.
- `executed_task_scripts/` - the 520 task scripts that were actually executed (sanitised), grouped by run folder.
- `RUN_COMMANDS.md` - commands by stage, environments, seeds.
- `figures/plot_figure5.py` - **reconstructed plotting script** (the original Figure 5 plotting script was not found); recomputes
  `figures/figure5_data.csv` from the released predictions and draws `figures/figure5_reconstructed.png`.
Third-party model code (VGGT, DINOv3, V-JEPA, Qwen3-VL, LTX-2.5, Cosmos) is not included; see R/MODEL_SOURCES.md.
Some docstrings / string literals still contain Chinese display labels of the original summary tables; comments are removed in the release build.
