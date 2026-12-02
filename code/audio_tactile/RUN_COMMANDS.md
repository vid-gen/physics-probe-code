# Audio (RealImpact) and tactile (RCT) experiments: run commands

Covers Tables 4, 7, 11, 12, 13, 17 and the "Material from Touch and Sound" paragraph of Section 4.
Commands are reconstructed from the run configurations and execution logs of the original runs
(`run_config.json`, `exec_log.txt`, job scripts). Paths use three environment variables:

| variable | meaning |
|---|---|
| `DATA_ROOT` | datasets: `RealImpact/hit0/<object>_hit0.npy` (first-hit subset of RealImpact), `rct/extracted/rct_dataset/...` (RCT) |
| `MODEL_ROOT` | weights: `hf/` (Hugging Face cache incl. `hf/beats/BEATs_iter3_plus_AS2M.pt`), tactile weights (see below) |
| `OUTPUT_ROOT` | working trees and outputs (`audio_encoder/`, `tactile/`) |

No figure in this area; all paper items are tables. Model sources / revisions: `MODEL_SOURCES.csv` at the package root.

## A. Audio (conda env `audio_enc`: Python 3.10, torch 2.6.0+cu124, transformers 4.57.6, timm, torchaudio)

Working tree: the scripts derive their root from `OUTPUT_ROOT`:
```bash
export OUTPUT_ROOT=/path/to/outputs DATA_ROOT=/path/to/data MODEL_ROOT=/path/to/models
mkdir -p $OUTPUT_ROOT/audio_encoder/{data,outputs}
cp -r code/audio_tactile/audio/src $OUTPUT_ROOT/audio_encoder/src
cp manifests/audio_tactile/realimpact/manifest_realimpact_full.csv manifests/audio_tactile/realimpact/material_labels_realimpact_v2.csv \
   $OUTPUT_ROOT/audio_encoder/data/
# the material splits are read from outputs/ri_probe/material_l4812/splits.json by the four-class probe:
mkdir -p $OUTPUT_ROOT/audio_encoder/outputs/ri_probe/material_l4812
python -c "import json;json.dump(json.load(open('manifests/audio_tactile/realimpact/splits_material.json'))['splits'],open('$OUTPUT_ROOT/audio_encoder/outputs/ri_probe/material_l4812/splits.json','w'))"
cd $OUTPUT_ROOT/audio_encoder
```

1. Data: `python src/download_realimpact_hit0.py` (first-hit subset, 50 objects), then
   `python src/build_realimpact_labels.py` and `python src/ri_build_manifest.py`
   (rebuilds `data/manifest_realimpact_full.csv`; the released copy is identical to the one used).
2. Encoder input clips (2 s, 16 kHz; `raw` = one global gain, used in the paper): `python src/ri_export_clips.py`
3. Features (GPU, one process each; outputs `outputs/ri/emb_<enc>_{raw,norm}.npy`, deleted after the runs):
   ```bash
   python src/ri_extract.py                      # BEATs, random BEATs (seed 0), log-mel statistics
   python src/ri_extract_audiomae.py --stage extract
   python src/ri_extract_ast.py --stage extract
   python src/ri_extract_whisper.py --stage extract
   python src/ri_extract_qwenomni.py --stage download && python src/ri_extract_qwenomni.py --stage extract
   ```
   (`--stage checks` / `--stage verify` run the self-checks recorded in the extraction summaries.)
4. Table 17, four-bin distance, central microphone, linear readout (5 object folds x seeds 0,1,2; split seed 0):
   ```bash
   python src/ri_distance_probe.py --stage all --n_perm 1000 --perm_probes linear --layers 4 8 12 --out_dir outputs/ri_probe/distance_l4812
   python src/ri_distance_probe.py --stage linear --layers 4 8 12 --encoders audiomae --out_dir outputs/ri_probe/distance_l4812_enc
   python src/ri_distance_probe.py --stage linear --layers 4 8 12 --encoders ast --out_dir outputs/ri_probe/distance_l4812_enc
   python src/ri_distance_probe.py --stage linear --layers 2 4 6 8 --encoders qwenomni --out_dir outputs/ri_probe/distance_l4812_enc2
   python src/ri_distance_probe.py --stage linear --layers 2 4 6 8 --encoders whisper --probes linear --versions raw --subsets mic7 \
       --save_heads $OUTPUT_ROOT/heads/distance --save_probs outputs/predictions/distance \
       --out_dir outputs/ri_probe_new/distance_whisper_fill/_parts/raw_mic7
   ```
   Whisper/Qwen layers are stored indices 2/4/6/8 = real layers 8/16/24/32. The released heads/probabilities of the
   selected configurations were produced by re-running only the selected configuration with saving switched on, e.g.
   `python src/ri_distance_probe.py --versions raw --subsets mic7 --pools mean --layers 8 --seeds 0 1 2 --stage linear --encoders beats --probes linear --save_heads $OUTPUT_ROOT/heads/distance --save_probs outputs/predictions/distance --out_dir outputs/ri_probe_new/e4_distance/beats_raw_mic7_mean_L8`
   (per-run test accuracies identical to the original runs).
5. Table 12, material held-out pair readout (linear projection = head `H1`; 4 folds x seeds 0,1,2; 200,000 + 200,000 test pairs per fold):
   ```bash
   python src/ri_material_probe.py --encoders beats,beats_rand,logmel --versions raw,norm --pools mean,onset --layers 4,8,12 --heads H0,H1,H2 --splits lomo,looobj --seeds 0,1,2 --out_dir outputs/ri_probe/material_l4812
   python src/ri_material_probe.py --encoders audiomae,ast --layers 4,8,12 ... --out_dir outputs/ri_probe/material_l4812_enc
   python src/ri_material_probe.py --encoders whisper,qwenomni --layers 2,4,6,8 ... --out_dir outputs/ri_probe/material_l4812_enc2
   ```
   (all other options as recorded in `readouts/audio_tactile/audio/selection_logs/ri_probe/material_l4812*/run_config.json`:
   pairs_per_class 200000, val_pairs_per_class 50000, lr 1e-3, max_epochs 100, patience 10, batch_size 8192, split_seed 0).
   Heads and per-pair scores of the selected configurations: same script with `--encoders <enc> --versions raw --pools <pool> --layers <stored layer> --heads H1 --splits lomo --seeds 0,1,2 --save_heads <dir> --save_scores <dir>`.
6. Table 13, four-class material classification (5 object-held-out folds, linear readout deterministic -> seed 0):
   ```bash
   python src/ri_material_multiclass.py --out_dir outputs/ri_probe/material_multiclass                     # BEATs, random BEATs, log-mel
   python src/ri_material_multiclass.py --splits outputs/ri_probe/material_l4812/splits.json --versions raw norm --pools mean onset \
       --seeds 0 1 2 --n_boot 10000 --stage probes --encoders audiomae ast --layers 4 8 12 --probes majority linear mlp \
       --save_heads $OUTPUT_ROOT/heads/material_multiclass --save_probs outputs/predictions/material_multiclass \
       --out_dir outputs/ri_probe_new/material_multiclass_enc
   # same with --encoders whisper qwenomni --layers 2 4 6 8, then --stage summary --encoders audiomae ast whisper qwenomni --layers 2 4 6 8 12
   ```
7. Selection of pool / layer (validation metric, ties -> shallower layer, then mean pooling) and all table values:
   `code/audio_tactile/audio/final/build_final.py` (original table builder; CPU, numpy + pandas). It reads the per-run results of
   all candidates and writes `selected_configs.csv`, the per-table csv files and an internal summary table (Chinese labels,
   kept as in the original). The paper configurations are listed in `readouts/audio_tactile/audio/selected_configs_paper.csv`. After steps 1–6, make the two generated experiment trees available to the builder. From the repository root:

   ```bash
   mkdir -p "$OUTPUT_ROOT/audio_release/extracted/audio_encoder/outputs" "$OUTPUT_ROOT/audio_release/work/audio_encoder/outputs"
   ln -s "$OUTPUT_ROOT/audio_encoder/outputs/ri_probe" "$OUTPUT_ROOT/audio_release/extracted/audio_encoder/outputs/ri_probe"
   ln -s "$OUTPUT_ROOT/audio_encoder/outputs/ri_probe_new" "$OUTPUT_ROOT/audio_release/work/audio_encoder/outputs/ri_probe_new"
   BUILD_FINAL_OUT="$OUTPUT_ROOT/audio_release/final" python -I code/audio_tactile/audio/final/build_final.py
   ```

   The archived `replay/audio_tactile/replay_level1.py` requires generated predictions assembled in its expected layout. See the [artifact guide](../../ARTIFACTS.md) for the available heads, thresholds and manifests.

## B. Tactile (conda envs `touch_probe` (Python 3.11, torch 2.11.0+cu128), `touch_tvl` (TVL), `touch_anytouch` (UniTouch, AnyTouch))

Working tree layout expected by the code (`OUTPUT_ROOT/tactile/work` = a copy of `code/audio_tactile/tactile` plus links):
```bash
mkdir -p $OUTPUT_ROOT/tactile/data/rct && ln -s $DATA_ROOT/rct/extracted $OUTPUT_ROOT/tactile/data/rct/extracted
cp -r code/audio_tactile/tactile $OUTPUT_ROOT/tactile/work && cd $OUTPUT_ROOT/tactile/work
ln -s $MODEL_ROOT/tactile_weights weights          # sparsh/*, sparsh-mae-base, ..., tvl-vitb, unitouch, anytouch, t3-large, vjepa1-vitl16, sparsh-dino-base-rand
ln -s $MODEL_ROOT/tactile_third_party third_party   # sparsh, tvl (official repositories, see MODEL_SOURCES.csv)
ln -s $MODEL_ROOT/tactile_third_party third_party_b # AnyTouch, UniTouch, jepa, t3
sed -i "s#<OUTPUT_ROOT>#$OUTPUT_ROOT#g" engine/tables/extra/S2.csv   # absolute feature paths of the additional encoders
```
Stage labels used by the code: S1 = main grid (Sparsh family, TVL), S2 = additional encoders and controls
(image/video encoders, UniTouch, AnyTouch, T3, random Sparsh, pixel baseline). Method labels: `P0` = cosine similarity,
`P1supcon` = contrastive linear projection (paper "Proj."), `P1pair` = pairwise-loss projection (not in the paper tables).

1. Index, splits and pairs: `scripts/02_build_manifest.py`, `scripts/03_make_splits.py`, `scripts/04_make_pairs.py` built the
   original index / partitions / test pairs; `python engine/prep_r1.py` rewrites paths, regenerates and checks the partitions
   and pairs for partitions 0/1/2 and builds the validation pairs. The released files in `manifests/audio_tactile/rct/` are
   these outputs (paths made relative).
2. Features (GPU):
   ```bash
   conda activate touch_probe
   python engine/extract.py --model sparsh-dino-base --input inmain      # likewise sparsh-dino-small, sparsh-dinov2-base,
   python engine/extract.py --model sparsh-mae-base --input inmain       # sparsh-ijepa-base (inmain), sparsh-vjepa-base (video4)
   conda activate touch_tvl && python engine/extract.py --model tvl-vitb --input inofficial
   conda activate touch_probe
   for e in dinov2-vitb14 mae-vitb16 ijepa-vith14 vjepa1-vitl16 t3-large sparsh-dino-base-rand pixel32gray; do
     python -I scripts/7?_extract_$e.py --selftest --full --bs 64 --workers 8; done
   conda activate touch_anytouch
   for e in unitouch anytouch; do python -I scripts/7?_extract_$e.py --selftest --full --bs 64 --workers 8; done
   ```
3. Readouts and evaluation, one unit per (configuration, partition, method); the paper uses partition 0 (`--seed 0`):
   ```bash
   conda activate touch_probe
   for cfg in <configuration names in readouts/audio_tactile/tactile/configs_and_metrics.csv>; do for m in P0 P1supcon; do
     python engine/evaluate.py --table engine/tables/grid_S1.csv engine/tables/extra/S2.csv --config $cfg --seed 0 --method $m \
         --out $OUTPUT_ROOT/tactile/work/outputs/S1; done; done
   python engine/aggregate.py --out $OUTPUT_ROOT/tactile/work/outputs/S1
   ```
   Projection: bias-free W (128 x d), supervised contrastive loss (temperature 0.1), batches of 32 materials x 4 presses x 1 frame,
   AdamW lr 1e-3, weight decay 1e-4, up to 50 epochs, epoch chosen by validation AUROC, training seed 0. Pixel baseline:
   per-fold PCA to 768 dims fitted on training-material frames (`engine/feat_transform.py`, saved as `xform_fold*.pt`).
4. Table values: pooled AUROC over the 5 test folds of partition 0 at press level (`rows_metrics.csv`, level `seq`);
   use your generated predictions for the historical aggregation in `replay/audio_tactile/replay_level1.py`.
