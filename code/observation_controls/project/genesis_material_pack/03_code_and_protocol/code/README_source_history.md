# Genesis material rendering

Run CPU asset/plan/audit/sheet commands using the genesis_sim2 environment with OMP_NUM_THREADS=4 (or less). The generator imports Genesis only on <node>. All rendered tasks go through the existing queue, never local GPU or new Slurm jobs.

The full plan contains 48 A groups x6 classes (three cameras each), plus 48 B groups x6 classes x2 paired shapes. Thus 864 simulations produce 1440 videos. `trial=true` marks 72 simulations /120 videos (one group per family per design). The original trial candidate plan contains 64 one-camera simulations at33 frames. The metal refinement adds three brighter metal candidates; its dedicated scan has24 videos including original metal and plastic/rubber references. Unrendered SHA fields in plans are null; completed metadata records actual content hashes.

```bash
python build_plan_material.py --groups-a 48 --groups-b 48 --seed 20261109 --output /PATH/R/plan_material.json
python build_plan_material.py --trial --seed 20261109 --selection /PATH/R/trial/selection.json --output /PATH/R/trial/plan_trial.json --replace
bash mk_render_tasks.sh /PATH/EXISTING_QUEUE_ROOT /PATH/R/trial/plan_trial.json /PATH/R/trial/data/01_data 4 trial 3 4
python audit_material.py --plan /PATH/R/plan_material.json --data /PATH/R/trial/data/01_data --out /PATH/R/trial
python sheets.py --plan /PATH/R/plan_material.json --data /PATH/R/trial/data/01_data --out /PATH/R/trial/sheets --candidates-plan /PATH/R/trial/plan_candidates.json --candidates-data /PATH/R/trial/candidates/01_data
```

`selection.json` maps each of metal,wood,plastic,rubber,glass,stone to a candidate index or c0/c1/c2/c3/c4/c5. Build the full and trial plans with the same seed and selection. Changing selections does not change sampled physics or splits. Texture and asset locations can be set with --texture-root/--asset-root. The locked plan requires --replace for a deliberate change.

Generator accepts --shard k/n, --limit, --ids (trajectory or episode IDs), --trial-only, --frames (diagnostic override), --force and --assets-root. It resumes only when all four files exist, content hashes match, and the render-input fingerprint (plan, frames, assets, generator source) matches. Three cameras share byte-identical states; incomplete simulations rerender all their views together. Output roots contain `<set>/<episode_id>/{video.npz,states.npz,physics_complete.json,episode_complete.json}`, `_timings/` per simulation and `_process/` initialization records.

Collision geometry stays native Box/Cylinder. Only the visual geom is replaced with a UV OBJ and explicit PBR material; see ../trial/renderer_notes.md for Genesis1.3.3 internals and glass limitations. No lights, scene colors or camera settings are changed. `--primitive-visual` provides a control with the same physics and reference primitive visual.

`benchmark_material.py` runs1/2/4 workers sequentially on the queue-assigned single GPU; its task header must reserve resources for4 processes. It records known PIDs and checks every exit status. Extrapolations must distinguish first-process compilation/import from warmed per-simulation costs and the shared-node benchmark conditions.

The approved full release uses metal c5, wood c2, plastic c0, rubber c2, glass c0 and stone c2; use the archived selection.json. Full rendering uses the full plan without --trial-only. All lighting remains unchanged. The inherited plan selection-status string retains its historical provisional wording; the authoritative final selection is selection.json and metal2/choice.md.

The generator binds EGL to the queue-assigned CUDA GPU by exact UUID via EGL_NV_device_cuda and checks the actual context. It rejects mismatches instead of silently rendering on another GPU. Device probes distinguish native NVIDIA EGL devices from unusable DRM aliases. Runtime caches are redirected under R/trial/cache by the queue script.

After measured full trials (per-process GPU peak2052MiB, lifetime RSS peak1545MiB), queue defaults reserve3GiB GPU/4GiB host per process. A four-worker benchmark should reserve12GiB GPU/16GiB host or more. Initial diagnostics used3/6 as requested and reached a lifetime RSS peak2405MiB; the revised4GiB host reserve covers that peak.
