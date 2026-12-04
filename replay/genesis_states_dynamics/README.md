# replay/genesis_states_dynamics

Before replay, run the experiment workflow in `code/genesis_states_dynamics/RUN_COMMANDS.md` and provide its generated predictions, features, or summaries at the paths expected by the selected script. Full generated outputs are not bundled with this release. Reference-based comparison scripts also need a local reference prediction set. The numerical results reported below are historical checks of the original experiments; they are not a fresh validation of a downloaded package.

| script | level | what it does |
|---|---|---|
| `replay_level1.py` | 1 (CPU, seconds) | Recomputes Table 14 (260 cells), Table 3 (110 values + 20 group ranks), Table 15 (18 cells incl. bootstrap CIs, same random stream as the original CI script) and Table 8 (38 counts) from locally generated per-sample predictions and the manifest, using the released readout math. Writes `replay_cells.csv` (cell level) and `replay_errors.csv`. |
| `replay_level3_heads.py` | 3 (GPU extraction + CPU head application) | Applies the released locked heads to freshly extracted features of a few episodes and compares with local reference predictions. |
| `paper_values.csv` | - | printed values parsed from the final LaTeX source. |

The intermediate Genesis features were deleted after the runs (see `DELETED_MATERIALS_AND_REBUILD.md`).
A new Level 2 check requires locally regenerated features and reference predictions.

Level-3 command used (DINOv3 ViT-L/16, first 8 episodes of the varying-mass scenario, 1 GPU, env `diffusion_encoder`):
```
export DATA_ROOT=<root with the original data package + cache/hf/modelscope/models> OUTPUT_ROOT=<root whose first_round/src -> code/genesis_states_dynamics/first_round_pipeline/src> MODEL_ROOT=<root with weights_manifests/>
cd code/genesis_states_dynamics/first_round_pipeline/scripts/genesis/image_encoders
python -I extract_ei2.py --model dinov3_vitl16 --limit 8
cd replay/genesis_states_dynamics
python replay_level3_heads.py --features-root $DATA_ROOT/first_round/features/genesis --config dinov3_vitl16_frame --task mass --n 8
```
Historical Level 3 results are recorded in `replay_errors.csv`. A new comparison run writes `replay_level3_dinov3_vitl16_frame_mass.csv`.
