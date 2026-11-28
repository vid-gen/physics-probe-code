# Native readout example data

`samples.npz` contains eight held-out examples and two released ridge readout heads:

| Scene | Target | Split seed | Samples |
|---|---|---:|---:|
| Friction | `future_displacement` | 91801 | 4 |
| Rotation | `future_angle` | 91801 | 4 |

The selection takes the first four test episode IDs stored in each released head file. The features are the matching `pred__ctxobj` rows from the baseline pooled predicted-token records. The head parameters include input means/scales, PCA components, ridge means, weights, and intercepts. Arrays retain their original float64 values.

`provenance.json` records original release paths, selected row indices, and episode IDs. The source files are part of the full experimental artifact release. The compact bundle is included with the code checkout.

Run from the repository root after installing NumPy:

```bash
python examples/native_readout.py --output-dir outputs/native_readout
```

The example imports `head_predict` and `r2` from the released `code/interventions_editors/native/core.py`. It applies preprocessing, PCA, and the trained ridge heads to the saved feature inputs, compares eight new predictions against the stored predictions with absolute tolerance `1e-10`, and writes `summary.json` and `predictions.csv`. A mismatch returns exit code 1; invalid input returns exit code 2.

Expected result: `PASSED: 8 predictions`, with maximum error below `1e-10`. Small floating-point differences depend on NumPy and BLAS. The subset R2 values describe these eight demonstration samples. The paper reports complete evaluation sets.

The supplied features were saved after the frozen V-JEPA 2.1 native predictor. This example runs the trained readout stage on CPU. Video encoding, token editing, and the native predictor forward pass belong to the full pipeline documented in `code/interventions_editors/native/RUN_COMMANDS_native.md`.

For automated checks, `--input-file` accepts another NPZ bundle with the same keys and shapes. Output directories must be outside the input-data directory, preserving the bundled inputs.
