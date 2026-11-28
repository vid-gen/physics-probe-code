# Material extraction adapter

`mstore.py` is the single renderer-manifest translation point. Configure `M_SET`
(`orig`, `yaw35`, `elev15`, `box`, `cylinder`, `anchor_friction`), `M_WIN`
(`w32`, `w33`), and optionally `M_MANIFEST` before starting Python. The default
manifest is the material package's `02_labels_and_splits/manifest_material.json`.
The optional `video_path` or `episode_dir` record field allows a mock manifest
to reference existing read-only videos. Relative paths resolve at the manifest.

- `perframe_m.py`: `--model dinov3_vitl16|vggt_1b --shard k/n --limit N`;
  encode frames 0–32 once, then readout conditions are frame-index means.
  `--reverse-check K` independently re-encodes reverse-ordered frames.
- `venc_m.py`: `--ckpt vjepa21_vitl|qwen3vl_8b_vis --dataset main
  --tasks material --modes ordered,static,terminal,shuffle,reverse --limit N`.
  For `anchor_friction`, use `--tasks friction`. All layers are preserved.
- `run_ltx_genesis_M.py`: `--group e0 --modes ordered --sigma selected
  --shard k/n --limit N`.
- `extract_cosmos_M.py`: `--model cosmos25_2b --group e0 --modes ordered
  --sigmas selected --shard k/n --limit N`.

For store models the groups are `e0` for ordered, `e12` for the combined
static/terminal/shuffle modes, and `rv` for reverse. Each group has one immutable
protocol. `mstore` serializes protocol creation with a model/group file lock;
queue dependencies on `feature_protocol_<group>.json` remain supported. Material and friction both select `t671`.

Outputs live under `features/genesis_mat/<set>/`: per-frame features in
`perframe/<model>_frame/`, venc in `w32/venc/<model>/main/`, and store features in
`w33/store/<model>/<group>/`. PID/store logs are under `M/`.

`M/readout/mfeat.py` provides `rows(task='material', win='w32', cond='normal')`
and `load(model, win, cond, rs, positions=None, dtype=np.float64)`.
Nine canonical conditions are normal/static/terminal/shuffle/reverse/yaw35/
elev15/box/cylinder. `anchor_normal` and `anchor_friction` both read the exact
128 locked friction records, with night-run window labels for w32.
`rows('friction', win)` also chooses the anchor rows; feature paths use their
`set='anchor_friction'` even when regression code calls the normal condition.

CPU verification is recorded in `cpu_check.json`: 54 synthetic schema/condition
reads, noise selection, layer selection, dtype, and exact frame indices; actual
anchor order/SHA/splits/labels and one real video prefix were also checked.
GPU extraction and queue submissions belong to the coordinating process.
