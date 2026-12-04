# readouts/events_physion_depth

Formal readout heads for this area. No Fixed/Refit distinction applies here (all heads are trained on the unmodified inputs).

- `intphys/<model>/` - IntPhys v3 readout heads for the six models of Table 5 / Table 17:
  `head_weights/intphys2/main/<head>_seed<s>_intphys2-sgkf5_seed<s>_fold<f>_<hash>.pt` for heads R0 (Mean linear), R1 (Stats MLP),
  R2-LSE (LSE, Table 5) and R3 (Attention): 4 heads x 3 seeds x 5 outer folds = 60 files per model. Each file contains the fold
  preprocessor (standardization mean/scale, PCA components if used), the logistic coefficients or the network state_dict, the selected
  candidate (layer, sigma, pooling, hidden size, dropout, L2) and the training epochs. `index.jsonl` lists them;
  `selection_log.json` (= original `selected.json`) records the inner-fold selection of every head, seed and fold including the
  decision thresholds; `run_protocol.json` holds the full protocol; `layers_used.csv` gives the modal selected layer used for the figures.
  Only the heads behind the paper numbers are included (no-PCA / fixed-sigma diagnostics, other heads R2-topk and R2b,
  control conditions and IntPhys 2019 dev heads are not included; their selections remain in `selection_log.json`).
  Load with `code/events_physion_depth/intphys/load_head.py`.
- `ssv2/<model>/` - SSv2 collision readouts: `R0` (linear), `R1` (statistics MLP), `R3` (attention, Table 5):
  `<head>_selection.pt` (state_dicts of the selected configuration for the three training seeds, selection record and curve),
  `<head>_selection.json`, `<head>_layer_curve.csv` (dev AUROC over candidate layers / C, i.e. the search log),
  `<head>_result.json` (configuration, training history, thresholds, dev/test probabilities and metrics with CIs).
- `physion/` - Physion++ ridge readouts (Tables 9 and 15), see `physion/README.md`.
- Native depth (Table 22) uses no trained readout; per-sequence alignment coefficients are in
  `predictions/events_physion_depth/depth/vda_native_out/<variant>/<seq>/coefs.json`.
- Genesis future-state heads (Table 5): `readouts/interventions_editors/fixed_future_heads/`.
