# Run commands: native V-JEPA 2.1-L predictor interventions (Table 22, Figure 6(c))

Reconstructed from the original queue task scripts and logs. All GPU steps used one H100 (8-24 GB host RAM per task) and the conda
environment `vjepa_probe` (PyTorch + the official facebookresearch/vjepa2 code; versions in `env/`). CPU-only steps (summaries, plots, replay) run in
any environment with numpy/matplotlib.

## Environment variables
| variable | meaning |
|---|---|
| `DATA_ROOT` | Local data root. The archived loader resolves the main clips via `GENESIS_MAIN_ROOT/data/<task>/<episode_id>/video.npz` and reads `GENESIS_MAIN_ROOT/locked_manifest.json`. For the decorrelated condition it uses `GENESIS_DECORRELATED_ROOT/data/` and `manifests/interventions_editors/decorrelated_supplement/{labels_decorrelated.csv,manifest_decorrelated.json}`. |
| `MODEL_ROOT` | `MODEL_ROOT/cache/venc_weights/vjepa21_vitl/vjepa2_1_vitl_dist_vitG_384.pt` (see MODEL_SOURCES, row vjepa21_vitl); official code checkout at `MODEL_ROOT/third_party/vjepa2` or `VJEPA2_REPO`. |
| `OUTPUT_ROOT` | token features (`features/genesis/vjepa21_vitl_native_tokens/`) and results (`results/native_vjepa21_interventions/`, `results/native_dose_controls/`). |
| `GENESIS_EDIT_LABELS` | label table of the main set (default `<release>/manifests/interventions_editors/labels_genesis_v1.csv`, shared with the pooled-feature interventions). |
| `PROBE_MATH_DIR` | directory with the Genesis protocol `probe_math.py` (only for the numpy cross-check in `heads.py`). |

Install the original friction and rotation inputs with `python tools/prepare_experiment.py native-edits --install`. For decorrelated friction, use `native-edits-decorrelated`. After installing the relevant scene, create the corresponding aliases once on Linux, from the repository root:

```bash
# Main friction and rotation
raw_main="$PWD/data/genesis/Genesis_受控实验对应包_20261009"
export GENESIS_MAIN_ROOT="$PWD/outputs/native_inputs/main"
mkdir -p "$GENESIS_MAIN_ROOT"
ln -s "$raw_main/01_数据" "$GENESIS_MAIN_ROOT/data"
ln -s "$raw_main/04_索引与验收/原始锁定清单.json" "$GENESIS_MAIN_ROOT/locked_manifest.json"

# Decorrelated friction
raw_decorrelated="$PWD/data/genesis/Genesis_P1-4去相关补充包_20261106"
export GENESIS_DECORRELATED_ROOT="$PWD/outputs/native_inputs/decorrelated"
mkdir -p "$GENESIS_DECORRELATED_ROOT"
ln -s "$raw_decorrelated/01_数据" "$GENESIS_DECORRELATED_ROOT/data"
```

The two conditions use separate video archives. For the full Table 22 comparison, install both selections. The [artifact guide](../../../ARTIFACTS.md) lists the raw input archives and retained readouts/editors.

```
source <conda>/etc/profile.d/conda.sh && conda activate vjepa_probe
export PYTHONDONTWRITEBYTECODE=1 DATA_ROOT=... MODEL_ROOT=... OUTPUT_ROOT=...
cd <release>/code/interventions_editors/native
```

## 0. Sanity check (optional, GPU)
`python smoke.py` - encoder/predictor path is bitwise identical to `native_core.predict_prefix`.

## 1. Context tokens, baseline predictions, fixed heads (GPU, one task per scene)
```
python extract.py --scene friction --no-enqueue
python extract.py --scene rotation --no-enqueue
python extract.py --scene friction_p14 --no-enqueue      # decorrelated friction supplement
```
Writes per-video token files to `OUTPUT_ROOT/features/...` and calls `heads.fit_all(scene)` ->
`results/native_vjepa21_interventions/heads/` (released in `readouts/interventions_editors/native_vjepa21/`).

## 2. Candidate apply rules and pre-registered selection (GPU, seed 91801)
```
for A in objonly covw clscenter clsleace; do
  for V in friction_mu speed_terminal; do python edit.py --scene friction --seed 91801 --var $V --iters 20 --batch 4 --apply $A --out-root cand_$A; done
  for V in damping_c omega_terminal;   do python edit.py --scene rotation --seed 91801 --var $V --iters 20 --batch 4 --apply $A --out-root cand_$A; done
done
python select_apply.py --no-enqueue        # -> apply_choice.json (released as editors/native_vjepa21/selection/apply_rule_selection.json); chosen: clsleace
```

## 3. Main edits (GPU, one task per scene x seed x variable; Table 22 and Figure 6(c))
```
# ITERS = 100 for seed 91801, 30 for 91802 and 91803 for param/state variables; 0 for control and oracle variables
for S in 91801 91802 91803; do
  for V in friction_mu speed_terminal end_position_y future_displacement; do
    python edit.py --scene friction --seed $S --var $V --iters $ITERS --batch 4 --apply auto --out-root edits_main
    python edit.py --scene friction_p14 --seed $S --var $V --iters $ITERS --batch 4 --apply auto --out-root edits_main
  done
  for V in damping_c omega_terminal omega_terminal_abs end_sin2yaw future_angle future_angle_abs; do
    python edit.py --scene rotation --seed $S --var $V --iters $ITERS --batch 4 --apply auto --out-root edits_main
  done
done
python save_erasers.py friction rotation friction_p14   # canonical eraser copies (released in editors/native_vjepa21/erasers/)
```
Random draws use `numpy.random.default_rng(<split seed>)` inside `edit.py`; donor pairing is deterministic.

## 4. Per-dose controls (GPU; not printed in the paper)
```
for D in 0.25 0.5 0.75 1; do
  python edit.py --scene friction --seed $S --var friction_mu --apply auto --dose-controls 10 --shuffle-draws 1 --doses $D --batch 4 \
      --out $OUTPUT_ROOT/results/native_dose_controls/friction_$S/friction_mu/d$D
done   # same for friction/speed_terminal, rotation/damping_c, rotation/omega_terminal
python edit.py --scene friction --seed $S --var friction_mu --apply auto --dose-controls 0 --shuffle-draws 1 --shuffle-mode global --batch 4 \
      --out $OUTPUT_ROOT/results/native_dose_controls/friction_$S/friction_mu/globalshuffle   # also speed_terminal, damping_c
```

## 5. Summaries and figures (CPU)
```
python summarize.py                  # native_dose.csv, native_ctx.csv, native_controls.csv, native_seedmean.csv (Table 22 = weights main, dose 1)
python summarize_dose_controls.py    # dose_controls.csv, dose_controls_seedmean.csv
python plot_dose.py obj ; python plot_dose_controls.py   # diagnostic dose-response figures (not the paper figure)
python ../figures/plot_figure6c.py   # reconstructed plotting script for Figure 6(c) (original paper plotting script not found)
```
`diag.py` (diagnosis of the earlier single-map version) and `build_labels.py` (independent rebuild of the edit-variable labels, agreed with the shared label table to <= 1.5e-6) are included for completeness.
`make_tasks.py` wrote the original queue task files (internal job queue, not released); the commands above are what those tasks ran.

## Level-3 replay (GPU, pending)
Re-extract 8-16 test videos with step 1 (`extract.py --scene friction --limit 16`) and re-run step 3 for `friction_mu` with `--limit-test 16`;
compare `preds.npz` with `predictions/interventions_editors/native/runs/friction_91801/friction_mu/preds.npz` (bf16 autocast: expect ~1e-3 differences).
