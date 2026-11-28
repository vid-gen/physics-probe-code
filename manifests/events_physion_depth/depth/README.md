# Native depth: frames and GT association

`frame_association/<variant>/<seq>_assoc.csv`: one row per input frame: `eval_idx`, `src_rgb_idx` (index in the full
RGB sequence), `rgb_path`, `rgb_ts`, `depth_path` (associated GT depth, empty if none within 20 ms), `dt_ms`,
`has_gt_assoc`, `pose_ok`, `pose_dt_ms`, `depth_path_index_pairing` (depth file under index pairing, audit only).
Paths are relative to `<DATA_ROOT>` (public Bonn RGB-D dynamic and TUM RGB-D fr3 datasets). Sequences: Bonn balloon2,
crowd2, crowd3, person_tracking, synchronous (crop = RGB frames 30-139 in the DepthCrafter sort order); TUM fr3
sitting_xyz, walking_halfsphere, walking_static, walking_xyz. No images or depth maps are included.
