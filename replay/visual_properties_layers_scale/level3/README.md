# Level-3 replay (fresh feature extraction)

`run_level3.sh` re-extracts DINOv3 ViT-L/16 block-24 features for the ABO mass set with the released code
(`code/visual_properties_layers_scale/probe_repo/scripts/v2_fair/00_extract.py`, conda env `diffusion_encoder`) and applies the released ridge
head (`readouts/.../layerwise/dinov3_vitl16/abo_mass_ridge/heads_all_layers/L24/`) with `level3_apply.py`, comparing every prediction with the
released per-image predictions (random-split test images with the random-split head, all other images with their leave-one-category-out head).

Runs recorded here:
* `level3_errors_cpu_smoke16.csv`: CPU smoke run on the first 16 manifest rows (`--limit 16 --device cpu`): 18 predictions, mean |difference| 0.005, max 0.017 log2 kg.
  The original features were extracted on GPU with bf16 autocast; on CPU the autocast path differs, so small differences are expected.
* `level3_errors.csv` (written by the GPU run, one H100, about 5 minutes): full set; see the area report for its status. If the file is missing, the GPU
  run had not started when the release was frozen; run `sbatch run_level3.sh` (or `bash run_level3.sh` on a GPU node) with DATA_ROOT / MODEL_ROOT / OUTPUT_ROOT set.
