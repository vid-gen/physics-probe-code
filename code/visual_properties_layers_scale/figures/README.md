# Figures 2, 3, 4, 11: plotting data and a reconstructed plotting script

The original plotting scripts of the final figures were not recovered. `plot_figures.py` is a **reconstructed plotting script**: it redraws
the four figures from the data files in this folder (style approximates the paper). It is not the script that produced the paper PDFs.

| File | Content |
|---|---|
| `figure2_data.csv` | per panel and model: final-block linear (ridge / LDA) and MLP scores as plotted (4 decimals) and their ranks (ties averaged). Pearson r and Spearman rho in the paper are computed on these values. The LTX-2.5 material point is the layer-wise run on its older, smaller PACO pair subset (0.540 / 0.637); Table 20 prints the full-PACO values (0.533 / 0.622). |
| `figure3_data.csv` | every plotted point of Figure 3: panel, model, block, relative depth (block index scaled to 0-100 %), value, readout (ridge for mass / speed / friction, LDA for material; test set, Genesis values averaged over three splits). |
| `figure4_data.csv`, `figure11_data.csv` | model-size points (final block): family, size, task, readout (linear / MLP), value and the released prediction file it was recomputed from. Figure 4 = linear readouts only. |

All points were checked against the vector PDFs of the paper (maximum difference 4e-4 in axis units for Figures 4 / 11, below 1e-4 for Figures 2 / 3).
