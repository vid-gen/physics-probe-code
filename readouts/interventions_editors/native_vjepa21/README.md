# Fixed readouts for the native V-JEPA 2.1-L predictor interventions

Used by paper Table 22, Figure 6(c) and the native-predictor numbers in Section 4 / Appendix F. All heads were fitted once on
**unedited** features and then frozen; edits never refit them. (Pooled-feature future heads used by Table 21, Figure 6(a)(b) and the Genesis
future columns of Table 5 are documented separately in `readouts/interventions_editors/README.md`.)

## Layout
- `heads/<scene>_<seed>/future__<target>.npz`: fixed **future** heads, input = pooled predicted future tokens (1664-d, teacher space).
  Targets: `future_displacement` (friction, friction_decorrelated), `future_angle` (signed) and `future_angle_abs` (rotation).
- `heads/<scene>_<seed>/ctx__<variable>.npz`: fixed **context** heads, input = pooled context tokens (1024-d), one per scene variable
  (edited variable itself, non-target variables, and the future target for the oracle diagnostics).
- `heads/<scene>_<seed>/heads_summary.json`: chosen pooling variant, ridge alpha, validation/test R2, and the agreement with an independent numpy refit.
- `baseline_pooled_features/<scene>_baseline_pooled.npz`: pooled features of every video of the scene (unedited), in label-file order
  (`episode_id`; `pred__<pool>` predicted-token pools, `ctx__<pool>` context-token pools). These are the inputs the heads were fitted on.

## Head file keys and prediction rule
`pp_mean, pp_scale` (per-dimension standardisation), `components` (16 x D PCA basis), `mean, intercept, weight` (ridge on the 16 PCA coordinates),
`alpha` (ridge strength), `variant` (pooling), `val_loss, val_r2`, `test_episode_id, test_truth, test_prediction`.
```
z = ((X - pp_mean) / pp_scale) @ components.T
prediction = (z - mean) @ weight + intercept
```
(`code/interventions_editors/native/core.py: head_predict`).

## Fitting protocol (code/interventions_editors/native/heads.py, core.fit_head)
For each candidate pooling variant: standardise and fit PCA-16 on train, ridge with alpha in {1e-3, 1e-2, 0.1, 1, 10, 100, 1000}, pick alpha by
validation MSE; choose the variant by (validation MSE, variant order, alpha); refit standardisation + PCA + ridge on train+val. Splits: label-file
columns `split_<seed>` (grouped). Pools: predicted tokens {global, late, time4, grid3, ctxobj}; context tokens {global, obj, late_obj}
(definitions in `editors/native_vjepa21/predictor_config.json`). Fitted in float64 on GPU, cross-checked against the numpy reference (max relative difference ~1e-14).
