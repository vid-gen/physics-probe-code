# Run commands: Physion++ (Tables 9 and 16)

Environment variables: `DATA_ROOT` (datasets; Physion++ under `$DATA_ROOT/physionpp`), `MODEL_ROOT` (encoder weights under
`$MODEL_ROOT/venc_weights/<ckpt>`), `OUTPUT_ROOT` (features under `$OUTPUT_ROOT/features_venc/physionpp`, readouts under
`$OUTPUT_ROOT/physionpp_results`), `VJEPA2_REPO` (official V-JEPA 2 repo at commit 204698b, V-JEPA 2.1 only),
`VIDEOMAEV2_REPO` (official VideoMAEv2 repo at commit 29eab1e). Code root: `C=code/events_physion_depth/physion`.
Conda environments: `vjepa_probe` (data preparation, V-JEPA 2/2.1, VideoMAEv2, Qwen3-VL extraction, all readouts),
`videoprism_jax` (VideoPrism extraction). Package versions: `env/`.

```bash
# 1. data (once)
bash $C/scripts/download_physionpp.sh                       # -> $DATA_ROOT/physionpp/raw/*.zip ; unzip into $DATA_ROOT/physionpp/extracted/{readout,test,human}
mkdir -p /tmp/nopy && cd /tmp/nopy                             # run the pkl readers from a directory without .py files
python -I $C/scripts/extract_meta.py readout $DATA_ROOT/physionpp/extracted/readout $DATA_ROOT/physionpp/meta --workers 8
python -I $C/scripts/extract_meta.py test    $DATA_ROOT/physionpp/extracted/test    $DATA_ROOT/physionpp/meta --workers 8
python -I $C/scripts/prep_frames.py readout $DATA_ROOT/physionpp/extracted/readout $DATA_ROOT/physionpp --workers 8
python -I $C/scripts/prep_frames.py test    $DATA_ROOT/physionpp/extracted/test    $DATA_ROOT/physionpp --workers 8
python -I $C/scripts/build_trials.py $DATA_ROOT/physionpp   # -> meta/trials.parquet (released: manifests/events_physion_depth/physion/trials.parquet)

# 2. features, one checkpoint per job (1 GPU; paper rows: vjepa2_vitl_256, vjepa21_vitl, videomaev2_g, videoprism_l, qwen3vl_8b_vis)
conda activate vjepa_probe        # videoprism_l: conda activate videoprism_jax
python $C/extract_physionpp.py --ckpt vjepa2_vitl_256 --splits readout,test

# 3. readout (1 GPU, fp64; deterministic; MLP seeds 20261024-26 only affect the contact task, not used here)
conda activate vjepa_probe
python $C/readout_physionpp.py --ckpt vjepa2_vitl_256 --device cuda   # -> $OUTPUT_ROOT/physionpp_results/vjepa2_vitl_256/{readout.json,preds.parquet,cv_curves.parquet,heads.pt}

# 4. label-only controls (CPU)
python $C/physion_controls.py --trials $DATA_ROOT/physionpp/meta/trials.parquet

# 5. paper numbers from released predictions (CPU)
python replay/events_physion_depth/physion/replay_physion_level1.py
```
Table 9 = `readout.json` -> `logmass` -> `ridge/best` -> `test_official` (`r2`, `r2_ci`); Table 16 = `speed` -> `ridge/best` ->
`test_official` (`r2`, `r2_scenario_demeaned`). Controls: `logmass_official`, `logmass_from_speed_official`, `speed_official`.
