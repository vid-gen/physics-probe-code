# Run summary: full PACO material for four video models, plus ABO mass for LTX-2.5

## Why the run was made
PACO material readout pools a model's feature cells that are covered by at least 50% of an instance mask; an instance with no such
cell was treated as invalid and dropped. DINOv3 ViT-L/16 and MAE ViT-L/16 use 40,561 of the 41,249 manifest instances (688 instances
form the shared exclusion set, mostly mask-read failures and instances invalid on the eligible 32x32 grids). Four video models had
dropped additional instances:
| Model | Instances used before | Missing vs DINOv3/MAE | Test pairs before (seen / held-out / same-category) | Reason |
|---|---|---|---|---|
| VideoMAEv2 ViT-g | 40,544 | 17 | 13,885 / 11,653 / 9,680 | 448 input side changes mask rescaling; 17 small instances reach only 0.43-0.497 coverage |
| VideoPrism Large | 40,540 | 21 | 13,875 / 11,647 / 9,677 | same, with 576 input side |
| LTX-2.5 | 31,274 | 9,287 | 8,229 / 6,978 / 5,815 | 32-pixel cells (16x16 grid at 512 input) |
| MiniMax-H3 | 31,274 | 9,287 | 8,229 / 6,978 / 5,815 | same |
| DINOv3 / MAE (reference) | 40,561 | - | 13,893 / 11,658 / 9,686 | |

## What changed
Only one rule: an instance that has no cell covered by >= 50% now pools its highest-coverage cell (ties averaged; zero-coverage cells
never count). Instances with at least one such cell are pooled exactly as before (bit-identical features). The rule is a switch whose
"off" state is the original code. Everything else (input protocol, resolution, layers, noise levels and noise seeds of the generative
models, read-out types and hyper-parameter grids, seeds, layer-selection rule, metrics) is unchanged.
Fallback instances among the used 40,561: VideoMAEv2 17, VideoPrism 21, LTX-2.5 9,287, MiniMax-H3 9,287. No used instance has zero
coverage on every cell. LTX-2.5 ABO mass already used the same 2,049 images and splits as DINOv3/MAE; it was re-run and reproduced
exactly.

## Main results (balanced accuracy, seen / held-out / same-category; PACO)
| Model | Unified LDA (selected layer) | MLP on that layer | Last-layer LDA | Layer-wise LDA (selected) | Layer-wise MLP (selected) |
|---|---|---|---|---|---|
| VideoMAEv2 ViT-g | 0.697 / 0.624 / 0.611 (L30) | 0.803 / 0.603 / 0.678 | 0.669 / 0.601 / 0.598 (L40) | 0.693 / 0.628 / 0.608 (L31) | 0.803 / 0.603 / 0.678 (L30) |
| VideoPrism Large | 0.778 / 0.648 / 0.655 (L21) | 0.815 / 0.636 / 0.689 | 0.766 / 0.626 / 0.634 (L28) | 0.776 / 0.649 / 0.653 (L22) | 0.814 / 0.629 / 0.687 (L22) |
| LTX-2.5 | 0.533 / 0.522 / 0.533 (L48, noise 0.42) | 0.622 / 0.552 / 0.550 | same as unified (L48) | 0.552 / 0.518 / 0.532 (L46) | 0.754 / 0.605 / 0.638 (L31) |
| MiniMax-H3 | 0.641 / 0.613 / 0.578 (L40, noise 0.42) | 0.721 / 0.593 / 0.614 | 0.564 / 0.530 / 0.542 (L50) | 0.676 / 0.615 / 0.579 (L34) | 0.724 / 0.588 / 0.607 (L35) |
LTX-2.5 ABO mass (log2-mass MAE, random split / held-out categories): unified ridge 1.213 / 1.942 (layer 29, noise 0.42),
MLP 0.823 / 1.812; final block (layer 48) ridge 1.577 / 2.237, MLP 1.110 / -; layer-wise selected (layer 30) ridge 1.191 / 1.832,
MLP 0.800 / 1.761.
Metric definitions: balanced accuracy = mean of the correct rates on same-material and different-material pairs (0.5 = chance);
log2-mass MAE = mean absolute difference of log2 predicted and true mass (1.0 = factor 2 on average).

## Reproduction policy
See `README.md` (AUROC reported, not gated, for linear read-outs; 1e-6 gate on all reported metrics; MLP differences reported).

## Open notes
1. The ">= 4 hard cells" sensitivity table keeps the original rule (no fallback) for all four models, so their pair sets differ from
   DINOv3/MAE there; these rows are not ranked and are not used in the paper.
2. The LTX-2.5 "MLP on the unified-selected layer" value dropped from 0.608 to 0.552 (held-out) because the validation-selected layer
   changed from 29 to 48 under the full instance set; at layer 29 the full-set MLP gives 0.606.
3. Layer-wise validation-selected LTX-2.5 results are released here as a supplement; the paper's LTX-2.5 row in the visual-property
   table uses the unified evaluation (several candidate layers, validation selection).
