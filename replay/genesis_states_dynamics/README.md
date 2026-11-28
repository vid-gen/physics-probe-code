# replay/genesis_states_dynamics

| script | level | what it does |
|---|---|---|
| `replay_level1.py` | 1 (CPU, seconds) | Recomputes Table 14 (260 cells), Table 3 (110 values + 20 group ranks), Table 15 (18 cells incl. bootstrap CIs, same random stream as the original CI script) and Table 8 (38 counts) from the released per-sample predictions and manifest, using the released readout math. Writes `replay_cells.csv` (cell level) and `replay_errors.csv`. |
| `replay_level3_heads.py` | 3 (GPU extraction + CPU head application) | Applies the released locked heads to freshly extracted features of a few episodes and compares with the released predictions. |
| `paper_values.csv` | - | printed values parsed from the final LaTeX source. |

Level 2 (released heads on saved features) is not possible: the intermediate Genesis features were deleted after the runs
(see `DELETED_MATERIALS_AND_REBUILD.md`).

Level-3 command used (DINOv3 ViT-L/16, first 8 episodes of the varying-mass scenario, 1 GPU, env `diffusion_encoder`):
```
export DATA_ROOT=<root with the original data package + cache/hf/modelscope/models> OUTPUT_ROOT=<root whose first_round/src -> code/genesis_states_dynamics/first_round_pipeline/src> MODEL_ROOT=<root with weights_manifests/>
cd code/genesis_states_dynamics/first_round_pipeline/scripts/genesis/image_encoders
python -I extract_ei2.py --model dinov3_vitl16 --limit 8
cd replay/genesis_states_dynamics
python replay_level3_heads.py --features-root $DATA_ROOT/first_round/features/genesis --config dinov3_vitl16_frame --task mass --n 8
```
Result: see `replay_errors.csv` (row "Level 3") and `replay_level3_dinov3_vitl16_frame_mass.csv` if present.
