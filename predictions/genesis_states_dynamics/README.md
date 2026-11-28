# predictions/genesis_states_dynamics

`table3_table14_per_sample_predictions.csv` (10 models x 26 targets x 3 partitions; all train/val/test rows of each scenario)
| column | meaning |
|---|---|
| model, config_id | paper column name and pipeline configuration id |
| task, target | Genesis scenario (mass, force, friction, gravity, rotation, kinematics = constant velocity, acceleration = sustained push, direction) and target name |
| partition_seed | grouped partition (91801/91802/91803) |
| condition | input condition (normal frame order) |
| episode_id, trajectory_id, group | sample ID, trajectory ID, base-condition group |
| split | train / val / test in this partition (paper numbers use test rows only) |
| truth, prediction | simulator ground truth and readout prediction (prediction of the head refitted on train+val) |
| constant_baseline | constant prediction (train+val mean) |

`table15_direction_per_sample_predictions.csv` (6 models x 3 partitions, 224 direction trajectories)
| column | meaning |
|---|---|
| truth_cos, truth_sin | cosine / sine of the true horizontal direction angle |
| pred_cos, pred_sin | readout prediction (angle = atan2(pred_sin, pred_cos)) |
| constant_cos, constant_sin | constant baseline |
(other columns as above; the 128 test rows are the same in all partitions)

Paper value = mean over partitions of the test-set metric (R2, or angular MAE in degrees). See `replay/genesis_states_dynamics/`.
