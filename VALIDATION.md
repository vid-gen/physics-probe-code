# Execution validation

## Bundled CPU examples

The examples were run in a fresh virtual environment with system site-packages disabled. The only runtime dependency was NumPy 2.5.3.

Both examples and all 27 tests passed in independent Windows x86-64 environments using **Python 3.12.14** and **Python 3.14.7**, each with NumPy 2.5.3. Both environments passed `pip check`.

| Example | Result |
|---|---|
| `examples/native_readout.py` | Eight held-out predictions from the released friction/rotation heads; maximum absolute error 4.44e-16 against the saved predictions |
| `examples/replay_observation_controls.py` | 966 source-summary comparisons with maximum error 0; all 648 Table 19 cells match; Figure 5 has 45 matching annotations and three documented last-digit differences |

The input arrays and prediction records come from the released experiments. Their source paths and sample identities are documented under `examples/data/`. The native example's subset metrics describe its eight samples; paper metrics use the complete evaluation sets.

The tests cover the CPU examples, package selection, installation, and the DINOv3 fixed-head scoring protocol.
Run `python -m unittest discover -s tests -v` from the repository root using the [CPU environment](README.md#first-run).

The GitHub Actions workflow targets Python 3.12 and 3.14 on Windows and Ubuntu. Hosted checks run after upload; the local environment above is the one tested during preparation.

## DINOv3 future motion from raw Genesis observations

The [Table 5 walkthrough](README.md#dinov3-future) was executed on Windows x86-64 with Python 3.12.14,
an RTX 5090, torch 2.12.1+cu130, torchvision 0.27.1+cu130 and Transformers 5.15.1. The inputs were
the main Genesis archive, the released future heads and the official DINOv3 ViT-L/16 backbone.
Each target averages the R² of three separate test partitions. The evaluation processed 164 unique
clips and produced 356 predictions across the three targets and partitions.

| Target | Original run, before display rounding | Fresh extraction and scoring |
|---|---:|---:|
| Displacement | 0.534700 | 0.534221 |
| Angular velocity | 0.058499 | 0.059733 |
| Signed accumulated rotation | 0.104060 | 0.105285 |

Scoring the regenerated features again with NumPy on CPU reproduced all 356 predictions. The
maximum absolute difference between the three original and newly extracted mean R² values was 0.00124
when rounded up to five decimal places.

## Other experimental workflows

The other full raw-input paths require the datasets, backbone checkpoints and model environments identified in their guides. The recorded checks below cover earlier CPU replays from saved experimental outputs. For newly generated features and predictions, follow the corresponding extraction and readout stages. Components that require refitting are listed in [rebuild guidance](DELETED_MATERIALS_AND_REBUILD.md).

Earlier local CPU replays covered native interventions, Genesis summaries, observation controls, pooled interventions, IntPhys2, SSv2, future states, native depth, IntPhys2 PCA, audio/touch, Physion++, and the full-PACO supplement. Native intervention replay compared 29,592 predictions with maximum absolute error 7.99e-15. Full-PACO replay compared 174 metrics with maximum error 2.22e-16 against stored run metrics.

Display-rounding and float16-argmax differences remain documented alongside the corresponding results. The visual-property/layer/scale replay requires the case-sensitive full artifact tree. See [`replay/REPLAY_ERRORS.md`](replay/REPLAY_ERRORS.md) for archived experimenter replay records and remaining checks.
