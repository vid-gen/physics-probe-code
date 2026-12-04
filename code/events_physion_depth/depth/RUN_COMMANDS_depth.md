# Run commands: native Video Depth Anything-B (Table 22)

Conda environment: `diffusion_encoder` (versions in `env/`). Variables: `DATA_ROOT` (Bonn sequences under
`$DATA_ROOT/depth/bonn/extracted/rgbd_bonn_<seq>`, TUM under `$DATA_ROOT/depth/tum/extracted/rgbd_dataset_freiburg3_<seq>`),
`MODEL_ROOT` (checkpoint at `$MODEL_ROOT/hf/misc/video_depth_anything_base_7231d0c/video_depth_anything_vitb.pth`),
`VN_OUT` (output root, default `$OUTPUT_ROOT/vda_native_out`), `VDA_REPO` (clone of the official repository at
4f5ae23172ba60fd7bc11ef671cca678842c7072), `VDA_RUNTIME_PKGS` (`pip install --target <dir> einops==0.4.1 easydict`).
Code root: `C=code/events_physion_depth/depth`. Each inference/evaluation call needs 1 GPU (<=10 GB).

```bash
conda activate diffusion_encoder
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 HF_HUB_OFFLINE=1
for v_s in bonn_lit:{balloon2,crowd2,crowd3,person_tracking,synchronous} bonn_full:{balloon2,crowd2,crowd3,person_tracking,synchronous} \
           tum_full:{sitting_xyz,walking_halfsphere,walking_static,walking_xyz}; do
  v=${v_s%%:*}; s=${v_s#*:}
  python $C/vn_infer.py --variant $v --seq $s      # 9 settings; shuffle seeds 0,1,2 = np.random.default_rng(seed).permutation
  python $C/vn_eval.py  --variant $v --seq $s
done
python $C/vn_aggregate_core.py --csv $VN_OUT/summary.csv --means $VN_OUT/dataset_means.csv
python $C/test_vn.py                                   # CPU unit test
python replay/events_physion_depth/depth/replay_depth_level1.py   # paper numbers from the released per-sequence/per-frame metrics
```
