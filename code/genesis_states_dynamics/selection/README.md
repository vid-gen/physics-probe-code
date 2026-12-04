# Reproduce the Genesis trajectory selection

The paper uses 1,332 trajectories across nine scenarios. To see which branches were excluded and why, open [excluded.csv](excluded.csv). Each row names the base group, the branch, and the trajectory that triggered the exclusion.

To recompute the selection, download [select_trajectories.py](select_trajectories.py) and [selection_inputs.npz](selection_inputs.npz) (1.77 MB) into the same directory. The archive contains the time, position, linear velocity, and angular velocity needed for the comparison, plus the candidate IDs, group membership, and original partitions. These two files and NumPy are sufficient to run the selection on CPU.

```bash
python -m pip install numpy
python select_trajectories.py --output-dir selection_results
```

| Output | Use |
|---|---|
| `selected.csv` | The 1,332 selected trajectory IDs, episode IDs, groups, branches, and three final train/validation/test assignments. |
| `direct_matches.csv` | The 36 candidate–reference pairs that meet the similarity thresholds, with their three maximum distances. |
| `excluded.csv` | All 108 excluded branches. `direct_match` flags a branch whose own trace matches a reference. `same_group` flags a sibling of a directly matched branch. |

To check the output against the published IDs and splits, download [GENESIS_SAMPLES.csv](https://huggingface.co/datasets/Agnoto/physics-probe-artifacts/resolve/main/GENESIS_SAMPLES.csv) and run:

```bash
python select_trajectories.py --output-dir selection_results --verify-manifest GENESIS_SAMPLES.csv
```

The check selects the main collection from that index and compares each trajectory's episode ID, scenario, group, and all three split assignments.

## Selection rule

1. Compare each of the 1,312 original candidates with each of the 608 earlier reference trajectories (797,696 pairs, including cross-scenario pairs). Align time to the start of each trajectory and subtract its initial position. Over the full interval covered by both trajectories, interpolate both traces linearly onto the union of their timestamps.
2. At each time point, compute the Euclidean distance between each pair of position, linear-velocity, and angular-velocity vectors. A pair matches when the **maximum over time** is below **0.01 m** for relative position, **0.02 m/s** for linear velocity, and **0.02 rad/s** for angular velocity. All three inequalities are strict.
3. Exclude every branch of a base group if any of its branches matches. This gives 36 directly matched branches in 36 groups and 72 additional branches from those groups. The remaining 1,204 original candidates enter the main set.
4. Add 128 direction trajectories spanning 32 new angles, each at four speeds. The held-out batch was checked against both earlier collections and within itself. Its check uses the held-out trajectory's timestamps over the common interval (at least 16 frames), interpolates the comparison trace, and applies the same three thresholds. No pair met them.
5. For each partition seed (91801, 91802, 91803), preserve the retained non-direction groups' original split assignments. For direction, sort the 24 retained original angle groups, permute them with NumPy `default_rng(seed + 400)`, and assign 16 groups to training and eight to validation. The 32 new angle groups form the test set in every partition.

| Scenario | Original candidates | Direct hits | Additional branches in matched groups | Original candidates retained | Added test trajectories |
|---|---:|---:|---:|---:|---:|
| Mass | 128 | 7 | 21 | 100 | 0 |
| Force | 128 | 3 | 9 | 116 | 0 |
| Contact | 160 | 18 | 18 | 124 | 0 |
| Direction | 128 | 8 | 24 | 96 | 128 |
| Friction, gravity, rotation, kinematics and acceleration | 768 | 0 | 0 | 768 | 0 |
| **Total** | **1,312** | **36** | **72** | **1,204** | **128** |

| Scenario | Candidate groups | Retained groups | Excluded group suffixes |
|---|---:|---:|---|
| Mass | 32 | 25 | `g005`, `g009`, `g013`, `g017`, `g021`, `g025`, `g029` |
| Force | 32 | 29 | `g021`, `g025`, `g029` |
| Contact | 80 | 62 | `g004`, `g005`, `g012`, `g013`, `g020`, `g021`, `g028`, `g029`, `g036`, `g037`, `g044`, `g045`, `g052`, `g053`, `g060`, `g061`, `g068`, `g069` |

For example, mass branch `clear18_mass_g005_b3` matched reference `hc17_mass_g001_b1`. Branches `b0`, `b1`, and `b2` of the same mass group were excluded with it. The CSV provides the equivalent lookup for force, contact, and direction.

## Input archive

`selection_inputs.npz` contains the 1,312 candidate traces, 608 reference traces, and 128 held-out traces. For trajectory index `i`, slice both `time` and `states` from `offsets[i]` to `offsets[i+1]` (exclusive). The nine state columns store XYZ position in metres, XYZ velocity in m/s, and XYZ angular velocity in rad/s, in that order. `trajectory_id`, `task`, `group`, `branch`, `collection` and `original_splits` have one row per trace. The original splits are ordered by the three seeds above. Reference traces are used only for comparison.
