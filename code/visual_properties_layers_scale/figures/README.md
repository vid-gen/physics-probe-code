# Plotting data for Figures 2, 3, 4 and 11

From the repository root, install the plotting dependencies and run the script. It reads the CSV files in this directory and writes the figures to the output directory you choose.

```bash
python -m pip install numpy pandas scipy matplotlib
python code/visual_properties_layers_scale/figures/plot_figures.py --out outputs/figures
```

The publication PDFs are `figure_probing_techniques_1_img.pdf` (Figure 2) and `figure_model_layers_combined.pdf` (Figure 3). The same command also writes PNG previews.

| Figure | Plotting data | What each row contains |
|---|---|---|
| 2 | [figure2_data.csv](figure2_data.csv) | Final-block linear and MLP scores and the corresponding model ranks for one task. Linear readouts use LDA for material and Ridge for mass, mean speed and friction. |
| 3 | [figure3_data.csv](figure3_data.csv) | A linear test score for one model, task and block. Genesis scores average three splits. |
| 4 | [figure4_data.csv](figure4_data.csv) | A final-block linear score for one model size and task. The linear rows in the Figure 11 CSV contain the same scores. |
| 11 | [figure11_data.csv](figure11_data.csv) | A final-block score for one model size, task and readout. |

### LTX-2.5 material readouts

Figures 2(b) and 3(b) use the full-PACO evaluation with 40,561 instances. The seen-material test contains 13,893 pairs. Figure 2(b) compares the final-block LDA and MLP balanced accuracies (0.5332 and 0.6223) and computes both correlations from the six models' unrounded scores. Figure 3(b) plots LDA balanced accuracy at each of the 48 blocks.

To recompute the LTX-2.5 scores, follow the [full-PACO run instructions](../../../paco_material_abo_mass/code/RUN_COMMANDS.md). The summary step writes `results/ltx25_22b/summary/lw_paco_full_long.csv` under `OUTPUT_ROOT`. Select `set=test`, `protocol=seen_S1`, and `metric=bacc`. Use `layer=48` with `readout=lda` and `mlp` for Figure 2(b), or select `readout=lda` and sort by layer for Figure 3(b). The [artifact catalog](https://huggingface.co/datasets/Agnoto/physics-probe-artifacts) lists the common PACO manifests in `manifests-001.zip`.
