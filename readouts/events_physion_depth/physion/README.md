# Physion++ readouts (Tables 9 and 16)

One directory per encoder used in the paper: `vjepa2_vitl_256` (V-JEPA 2 ViT-L, 256-resolution checkpoint, 384-pixel
input), `vjepa21_vitl` (V-JEPA 2.1 ViT-L), `videomaev2_g` (VideoMAEv2 ViT-g), `videoprism_l` (VideoPrism Large),
`qwen3vl_8b_vis` (Qwen3-VL-8B vision tower before the merger).

* `heads.pt` (torch pickle of plain dicts/arrays; load with `weights_only=False`): for `logmass` and `speed` (and the
  secondary targets) `['<task>']['ridge'][pool]` with `scaler_mean`, `scaler_scale` (StandardScaler fitted on all 800
  readout clips; 133 for logmass), `coef`, `intercept`, `alpha`; `pool` in {global, mask, concat, best}; `best` is the
  CV-selected readout used in the paper. Prediction = ((x - scaler_mean) / scaler_scale) @ coef + intercept, where x is the
  time-mean feature of the selected layer and pooling (concat = [global, mask]).
* `readout.json`: all metrics; `<task>.ridge/best.selection` = selected pooling, layer (0-based block index) and alpha
  with its CV score; `test_official` = numbers printed in the paper.
* `cv_curves.parquet`: selection log - CV score of every task x head x pooling x layer x hyperparameter.

Selected readouts (pool, 0-based layer, alpha): mass - V-JEPA 2 L mask/17/0.1; V-JEPA 2.1 L concat/14/0.1;
VideoMAEv2 g mask/39/100; VideoPrism L concat/27/316.2; Qwen3-VL-8B concat/5/1000. Speed - V-JEPA 2 L mask/20/31.6;
V-JEPA 2.1 L mask/21/100; VideoMAEv2 g concat/13/316.2; VideoPrism L concat/27/100; Qwen3-VL-8B concat/8/316.2.
Alpha grid 10^[-1..6] in half-decade steps; 5-fold CV on the readout set (folds `cv5` in the manifest).
The heads also contain the object-contact-prediction readouts of the same run (not reported in the paper).
