# Check your results

## CPU readout example

Follow the [CPU setup](README.md#first-run) and open `outputs/native/predictions.csv`. Compare the eight predicted values with their references. Open `outputs/native/summary.json` for the maximum absolute difference and the pass status.

<a id="table-18"></a>

## Recalculate Table 18 (Genesis observation changes)

From the repository root, run the observation-control example with the Python interpreter from the CPU environment.

**Linux or macOS**

```sh
.venv/bin/python examples/replay_observation_controls.py --output-dir outputs/observation
```

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe examples/replay_observation_controls.py --output-dir outputs/observation
```

Open `outputs/observation/summary.json` and check the `table18` entry for 648 exact matches. Use `outputs/observation/comparisons.csv` to inspect a particular cell or Figure 5 annotation.

## Compare the DINOv3 future predictions with Table 5

Run the [Genesis future-state guide](code/events_physion_depth/RUN_COMMANDS.md#genesis-future). In `outputs/dinov3-future/metrics.csv`, select the `mean` row for each target to compare its three-split mean test R² with the paper.

| Target in the CSV | Table 5 mean test R² |
|---|---:|
| `displacement` | 0.535 |
| `angular-velocity` | 0.058 |
| `rotation` | 0.104 |

To trace a result to individual videos, open `predictions.csv` in the same directory. Filter by target and split, then compare each episode's prediction with its ground truth.

## Check another paper result

Find the table or figure, model and target in the [paper-to-code map](PAPER_RESULTS_MAP.md). Follow its [experiment guide](README.md#experiment-index) to generate the corresponding predictions and compute the reported metric.

## Run the repository tests

From the repository root, install the test dependencies and run dependency and unit checks with the same interpreter used for the CPU example. The ABO tests check image lookup, mask generation, and consistency between the labels and pair manifests. The [ABO construction guide](ABO_DATA.md) reports the pixel comparisons with the original experiment masks.

**Linux or macOS**

```sh
.venv/bin/python -m pip install -r requirements-test.txt
.venv/bin/python -m pip check
.venv/bin/python -m unittest discover -s tests -v
```

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
