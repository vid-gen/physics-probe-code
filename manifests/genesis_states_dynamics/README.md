# manifests/genesis_states_dynamics

Genesis main set: 1,332 trajectories (one fixed camera, blue target), 364 base-condition groups, 9 scenarios.
Videos are not released; they can be regenerated with `code/genesis_states_dynamics/data_generation/`.

| file | content |
|---|---|
| `genesis_main_manifest.csv` | one row per episode, in the order used by all readouts: IDs, scenario (`task`), group/branch, partition labels `split_91801/2/3`, `source` (`source` = original collection, `fresh` = 128 held-out-direction trajectories), all generating parameters (mass, force, mu, gravity, speed, direction, omega, damping, vz, force direction/pulse, start position, wall position, seconds, visible prefix frames, observation/future seconds) and all labels (end positions, mean velocities/speeds, accelerations, angular quantities, future quantities, direction cos/sin, contact). List-valued fields are JSON strings. |
| `genesis_main_splits.json` | for each partition seed the episode IDs of train/val/test, and episode -> group. Groups never cross splits. |
| `genesis_main_generation_records.csv` | per episode: simulator trajectory/state hashes, measured mass, first wall-contact time, number of frames, video hash, mask statistics, camera configuration. |
| `genesis_main_simulator_states.npz` | simulator states per episode (`<episode_id>/position`, `velocity`, `quaternion`, `angular_velocity`, `time`, `wall_contact`, `force_frame_start`), the source of all labels. |

Partition sizes (train/val/test trajectories): 91801 622/306/404, 91802 622/314/396, 91803 606/322/404.
The scenarios of Table 8 map to `task` as: Varying mass = mass, Varying force = force, Varying friction = friction,
Free fall = gravity, Rotation = rotation, Wall approach = contact, Varying direction = direction,
Constant velocity = kinematics, Sustained push = acceleration.
