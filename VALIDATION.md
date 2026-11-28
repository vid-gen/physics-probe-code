# Execution validation

## Bundled CPU examples

The examples were run in a fresh virtual environment with system site-packages disabled. The only runtime dependency was NumPy 2.5.3.

Local environment: **Windows x86-64, Python 3.14.7, NumPy 2.5.3**. `pip check` passed. The scripts were also invoked from outside the repository to test path handling.

| Example | Result |
|---|---|
| `examples/native_readout.py` | Eight held-out predictions from the released friction/rotation heads; maximum absolute error 4.44e-16 against the saved predictions |
| `examples/replay_observation_controls.py` | 966 source-summary comparisons with maximum error 0; all 648 Table 19 cells match; Figure 5 has 45 matching annotations and three documented last-digit differences |

The input arrays and prediction records come from the released experiments. Their source paths and sample identities are documented under `examples/data/`. The native example's subset metrics describe its eight samples; paper metrics use the complete evaluation sets.

The example tests cover normal execution, invalid or missing inputs, altered predictions, numerical disagreement, and preserving input files. Run them with the command in the [README](README.md#quick-start).

The GitHub Actions workflow targets Python 3.12 and 3.14 on Windows and Ubuntu. Hosted checks run after upload; the local environment above is the one tested during preparation.

## Full experimental workflows

The complete raw-input path requires the recorded datasets, backbone checkpoints, and model environments. Full foundation-model extraction and native-predictor forward passes have yet to be rerun during local release preparation. Their commands are in the experiment guides, and missing components are listed in [rebuild guidance](DELETED_MATERIALS_AND_REBUILD.md).

Earlier local CPU replays covered native interventions, Genesis summaries, observation controls, pooled interventions, IntPhys2, SSv2, future states, native depth, IntPhys2 PCA, audio/touch, Physion++, and the full-PACO supplement. Native intervention replay compared 29,592 predictions with maximum absolute error 7.99e-15. Full-PACO replay compared 174 metrics with maximum error 2.22e-16 against stored run metrics.

Display-rounding and float16-argmax differences remain documented alongside the corresponding results. The visual-property/layer/scale replay requires the case-sensitive full artifact tree. See [`replay/REPLAY_ERRORS.md`](replay/REPLAY_ERRORS.md) for archived experimenter replay records and remaining checks.
