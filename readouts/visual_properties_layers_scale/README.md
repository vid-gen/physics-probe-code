# Readouts: visual object properties, readout type, layers and model size

All readouts in this folder were fitted on the standard (unmodified) inputs. There are no Fixed / Refit variants in this part of the
paper (observation-condition readouts are released under `readouts/observation_controls/`). Rows owned by the full-PACO supplement
are in `supplement_full_paco_20261112/readouts/`. Features are not released (see `DELETED_MATERIALS_AND_REBUILD.md`); every head
applies to features re-extracted with `code/visual_properties_layers_scale/` (same model, key, input protocol).

## Layout
| Folder | Readout | Used for |
|---|---|---|
| `single_image/<model>/abo_mass_ridge/` | ridge on ABO mass (random split + 49 leave-one-category-out folds) | Table 2, Figures 4 / 11 |
| `single_image/<model>/{abo,paco}_material_lda/` | LDA material-pair readout (also logistic regression and cosine) | Tables 2, 10, Figures 4 / 11 |
| `layerwise/<model>/abo_mass_ridge/heads_all_layers/<key>/` | ridge, every block | Figure 3, Tables 2 / 20 |
| `layerwise/<model>/abo_mass_mlp/heads_final_block/<key>/fold_random_split.pt` | mass MLP, final block | Table 20, Figure 2 |
| `layerwise/<model>/paco_material_lda/heads_selected_layer/<key>/` | LDA at the validation-selected block (heads of other blocks were not saved) | Table 2 |
| `layerwise/<model>/paco_material_mlp/heads_final_block/<key>/S1/weights/` | material MLP, final block, seen-material split | Table 20, Figure 2 |
| `genesis_friction/<model>/` | Genesis friction set, ridge and MLP for every layer, 3 splits | Tables 20, Figures 2-4, 11 |
| `model_size/<model>/` | final-block heads of the size families that are not elsewhere (DINOv3 S/B/H+/7B mass ridge and MLP, material MLP; V-JEPA 2.1 B/g/G mass and material MLP) | Figures 4 / 11 |
| `*/selection/` | selection logs: `selected.json` (selected key and rule), `candidates.csv` (validation score of every candidate key and its test score, reported only) | layer / noise selection |

## File formats
* Ridge heads (`head.npz` + `head.json`): one entry per fold (`in_domain_test`, `loco_heldout_<category>`): `mean`, `scale`, `coef`, `intercept`, `alpha`.
  Prediction: `pred_log2 = ((X - mean) / scale) @ coef + intercept`, X = mask-weighted pooled feature of the key (float32 features, fp64 maths).
* LDA material heads (`head.npz` + `head.json`): per split (`S1`, `S2_f0..3`, `S3`) and readout: `pca_mean`, `pca_comps`, `pca_scale` (PCA whitening to 64 dims),
  `lda_xbar`, `lda_scalings`, `threshold`. Score of a pair: `cos(l2(pca(l2(x)) - xbar) @ scalings)` of the two instances; same material if score >= threshold.
  Logistic regression (R1: `C`, `b`, scaler) and cosine (R0: threshold) are stored in the same file.
* Mass MLP (`fold_random_split.pt`): `scaler_mean`, `scale`, 3 seed `state_dicts`, architecture string, selected `h`, `p`, `wd`; prediction = mean of the three seeds.
* Material MLP (`weights/<h>_<p>_<wd>_s{0,1,2}.pt`): state_dicts of the selected configuration (3 seeds; Linear(D,h)-GELU-Dropout-Linear(h,h)-GELU-Dropout-Linear(h,64)).
  The input preprocessing (L2 normalisation followed by a StandardScaler fitted on the training instances of the split) was not saved; it is
  deterministic and is rebuilt from the training-instance features (see the deleted-materials note). The decision threshold is the `threshold`
  column of the corresponding `metrics.csv` in `predictions/`.
* Genesis heads: `ridge/<task>_<seed>_pca16_ordered_target/layer_preprocessing.npz` (`pp_mean`, `pp_scale`, `components` for every layer, fitted on train+val),
  `<target>/layer_heads.npz` (ridge per layer: `alpha`, `mean`, `intercept`, `weight`), `locked_head.npz` (validation-selected layer).
  Prediction: `z = ((x - pp_mean) / pp_scale) @ components.T`; `y = (z - mean) @ weight + intercept`.
  `mlp/friction_<seed>/<target>/layer_heads_mlp.npz`: 16-128-1 MLP per layer (`0.weight`, `0.bias`, `2.weight`, `2.bias`, `label_mean`, `label_scale`, selected `wd`, `epochs`).
  The `layer` field is 1-based (block index; 0 = VGGT encoder output); array index = position on the layer axis (`feature_axis.json`).

## Heads that were not saved by the original runs
Single-image ridge / LDA heads of SigLIP 2 Base, MAE ViT-L/16, FLUX.1-schnell, DINOv3 ViT-S/B/H+/7B (candidate-layer protocol) and the MiniMax-H3 mass ridge
were not written by the original runs; their folders contain the selection logs only. The readouts are closed-form (ridge with validation-selected alpha;
PCA-whitened LDA) and are rebuilt exactly by re-running `e_r_run_readout.py` with `V2F_SAVE_HEADS` on re-extracted features
(the same procedure reproduced the saved predictions of other models to 1e-13). For DINOv3 S/B/H+/7B the final-block mass ridge heads from
the later re-extraction are in `model_size/<model>/abo_mass_ridge/` (that re-extraction reproduced the candidate-layer results bit for bit).
