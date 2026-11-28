# Manifests: observation controls (Figure 5, Table 19)

Videos are not released. This directory lists the samples, labels, splits and condition definitions actually used, and the
generation parameters of the three supplementary Genesis data packages (their generation code is in
`code/observation_controls/project/genesis_*_pack/` and `code/observation_controls/project/paper_runs_20261108_night/new_shapes/gen/`).

## Files
| file | content |
|---|---|
| `genesis_main_labels_w32.csv`, `..._w33.csv` | Genesis main set, mass (100 videos / 25 groups), friction (128 / 32) and constant-velocity (192 / 48) batches: episode_id, group, trajectory, split per seed (91801/91802/91803), all labels recomputed over the observation window (w32 = frames 0-31 for DINOv3-L, V-JEPA 2.1-L, Qwen3-VL-8B, VGGT-1B; w33 = frames 0-32 for LTX-2.5, Cosmos). Used by the normal, first/last-frame, shuffle, reverse, yaw35 and elev15 conditions (labels and splits are unchanged across these conditions). |
| `genesis_new_shapes_labels_w32.csv`, `..._w33.csv` | new-shape package: 840 videos = box and cylinder x (mass 100 + friction 128 + constant velocity 192); shape, group, condition_id (paired box/cylinder trajectories), splits, labels. |
| `genesis_viewpoint_samples.csv` | the 840 re-rendered viewpoint samples used (420 main-set episodes x {yaw35, elev15}): sample_id, source episode, group, and splits. |
| `genesis_viewpoint_camera_check.json` | camera parameters of the two new views (yaw +35 deg; elevation +15 deg; same distance and field of view) and the pose-replay check (max position / quaternion error 0). |
| `genesis_material_labels.csv` | synthetic-material package: 1440 videos = 5 video sets (orig, yaw35, elev15 of the original-shape design A; box, cylinder of the new-shape design B) x 288 (48 groups x 6 materials); material, colour family, surface parameters, density, mass, friction, launch speed/direction, and splits per seed. |
| `samples_used_regression.csv`, `samples_used_material.csv` | every (condition, target, episode) that entered a released prediction, with its split per seed (identical for all models). |
| `condition_frame_indices.json` | exact frame indices fed to the encoders for each condition (32- and 33-frame inputs); two-frame block permutation from `default_rng(92321).permutation(16)`; for 33-frame inputs frame 16 stays in place. |
| `data_packages/new_shapes/` | generation plan and manifest of the new-shape package (friction/constant-velocity batch) and of its mass-batch supplement. |
| `data_packages/material/` | generation plan (864 simulations, seed 20261109), manifest and split summary of the synthetic-material package. |
| `data_packages/viewpoint/groups_and_splits.json` | groups and splits of the viewpoint (camera) part of the Genesis extension package. |

## Data packages and how the conditions were built
- **Temporal conditions** (first frame, last frame, two-frame block shuffle, reversal) reuse the main-set videos; only the frame
  indices change (`condition_frame_indices.json`). Labels always describe the original forward trajectory.
- **Viewpoint (yaw 35 deg, elevation 15 deg)**: the camera part ("01 new viewpoints") of the Genesis extension package. The saved
  simulator poses of the same trajectories were replayed and rendered from two new cameras (azimuth +35 deg; elevation +15 deg; same
  distance and field of view); states, labels, groups and splits are those of the main set; vx/vy stay in world coordinates.
  Generation code: `project/genesis_extension_pack/03_code_and_protocol/physics_camera_20260923/` (render.py, prepare.py, protocol.json).
- **New shapes (box, cylinder)**: new simulations (seed 20261107; mass supplement 2026-11-08). Box = the original 0.45 m cube;
  cylinder = upright, height 0.45 m, radius 0.2539 m (same base area, volume and mass 1 kg). Each condition (group x branch) is rendered
  once per shape with identical physical parameters and splits, so box/cylinder pairs are matched; initial conditions are newly sampled
  relative to the main set (friction: v ~ U(3.21, 3.49) m/s, direction ~ U(-6.5, 6.5) deg; constant velocity: vx ~ U(-0.60, 0.60),
  vy ~ U(-0.42, 0.42), vz ~ U(-0.36, 0.36) m/s). Hence "Box: new trials" tests new conditions and "Cylinder" additionally changes geometry.
  Code: `project/genesis_new_shapes_pack/03_code_and_protocol/` and `.../05_mass_batch_supplement/03_code_and_protocol/`.
- **Synthetic materials**: six materials (metal, wood, plastic, rubber, glass, stone) with specified appearance and overlapping
  density/friction ranges; objects slide after an initial horizontal velocity. Two designs of 48 groups (one trajectory per material);
  design A rendered from the original camera and the two new cameras, design B as paired boxes and cylinders; 3 grouped partitions with
  24 / 12 / 12 groups. Glass uses alpha transparency without refraction and casts no shadow. This set is separable from appearance
  alone (first-frame pixel-statistics MLP baseline = 1.000 on all five video sets), so Refit scores are near ceiling and only the
  Fixed transfer is informative. Code: `project/genesis_material_pack/03_code_and_protocol/` (`reproduce.sh prepare|render|audit`);
  texture images are not shipped (regenerate with `code/textures.py`).

## Not part of the paper
The same runs also produced an ABO turntable-video material control (real product turntables, 998 objects). ABO provides a single
elevation only, so its "viewpoint" substitute was a start azimuth shifted by +180 deg (frames 36-67 of the 72-frame turntable). This
control does not appear in the final paper and is not released.
