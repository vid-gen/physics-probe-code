# Observation-control example data

The two gzip CSVs contain the released per-sample predictions. Reference CSVs come from `replay/observation_controls/`. `provenance.json` records their source paths and expected comparison counts.

The example recomputes 648 Table 18 cells and 48 Figure 5 annotations. Three documented Figure 5 last-digit differences are retained. It computes metrics from stored predictions; feature extraction and readout training use the full experiment pipelines.
