"""an earlier pipeline stage: Genesis main-set feature extraction tasks (priority 0)."""
import os
import sys
sys.path.insert(0, os.path.join(os.environ.get('DATA_ROOT', '.'), 'temporal_and_shape_controls/temporal_controls/tasks'))
from mk import task, T4, MW

EX = T4 / 'temporal_controls/extract'
FE = T4 / 'features/genesis_main'
GREP = ' 2>&1 | grep -v "leaked\\|nanobind\\|skipped remainder\\|refleaks"'
C3 = 'mass,friction,kinematics'

for k in range(3):
    task(f'0_temporal_dinov3_vitl16_perframe-s{k}of3', 7, 8, f'{MW} pf-dinov3-s{k} python -I perframe.py --model dinov3_vitl16 --shard {k}/3',
         cwd=EX, comment='DINOv3-L per-frame features, frames 0..32, all 24 layers, 1332 videos (Genesis main set)')
for k in range(8):
    task(f'0_temporal_vggt_1b_perframe-s{k}of8', 25, 12, f'{MW} pf-vggt-s{k} python -I perframe.py --model vggt_1b --shard {k}/8',
         cwd=EX, comment='VGGT-1B per-frame features, frames 0..32, enc + 24 aggregator block-pairs, 1332 videos')
for m, g, h in (('vjepa21_vitl', 4, 8), ('qwen3vl_8b_vis', 5, 12)):
    task(f'0_temporal_{m}_w32-e0', g, h, f'export P_WIN=w32; {MW} {m}-w32-e0 python -B venc_win.py --ckpt {m} --dataset main --modes ordered '
         f'--out-root {FE}/w32/venc_e0', env='vjepa_probe', cwd=EX, comment=f'{m}: frames 0..31, normal condition, all layers, 1332 videos')
    task(f'0_temporal_{m}_w32-e12', g, h, f'export P_WIN=w32; {MW} {m}-w32-e12 python -B venc_win.py --ckpt {m} --dataset main --tasks {C3} '
         f'--modes static,terminal,shuffle --out-root {FE}/w32/venc_e12', env='vjepa_probe', cwd=EX,
         comment=f'{m}: frames 0..31, repeated first / repeated last / two-frame-block shuffle, mass+friction+kinematics (420 videos)')
    task(f'0_temporal_{m}_old-anchor', g, h, f'export P_WIN=old; {MW} {m}-old python -B venc_win.py --ckpt {m} --dataset main '
         f'--tasks {C3},rotation --modes ordered,static,terminal,shuffle --out-root {FE}/old/venc', env='vjepa_probe', cwd=EX,
         comment=f'{m}: previous window (rint(linspace(0,32,32))), 4 conditions, mass+friction+kinematics+rotation (612) - anchors and deletion reproduction')
for k in range(4):
    task(f'0_temporal_ltx25_22b_NOLOCAL_w33-e0-s{k}of4', 31, 60, f'export P_WIN=w33; {MW} ltx-w33-e0-s{k} python run_ltx_genesis_P.py --group e0 '
         f'--modes ordered --sigma selected --shard {k}/4{GREP}', env='ltx25_probe', cwd=EX,
         comment='LTX-2.5: frames 0..32 (1+8k), normal, all 48 blocks at sigma*, 1332 videos')
    task(f'0_temporal_cosmos25_2b_w33-e0-s{k}of4', 17, 16, f'export P_WIN=w33; {MW} cosmos-w33-e0-s{k} python -I extract_cosmos_P.py --model cosmos25_2b '
         f'--group e0 --modes ordered --sigmas selected --shard {k}/4', env='cosmos_probe', cwd=EX,
         comment='Cosmos-Predict2.5-2B post-trained: frames 0..32 (1+4k), normal, all 28 blocks at sigma*, 1332 videos')
for k in range(3):
    task(f'0_temporal_ltx25_22b_NOLOCAL_w33-e12-s{k}of3', 31, 60, f'export P_WIN=w33 P_TASKS={C3}; {MW} ltx-w33-e12-s{k} python run_ltx_genesis_P.py '
         f'--group e12 --modes static,terminal,shuffle --sigma selected --shard {k}/3{GREP}', env='ltx25_probe', cwd=EX,
         comment='LTX-2.5: repeated first / repeated last / two-frame-block shuffle (native 33-frame rule), 420 videos')
    task(f'0_temporal_cosmos25_2b_w33-e12-s{k}of3', 17, 16, f'export P_WIN=w33 P_TASKS={C3}; {MW} cosmos-w33-e12-s{k} python -I extract_cosmos_P.py '
         f'--model cosmos25_2b --group e12 --modes static,terminal,shuffle --sigmas selected --shard {k}/3', env='cosmos_probe', cwd=EX,
         comment='Cosmos: repeated first / repeated last / two-frame-block shuffle (native 33-frame rule), 420 videos')
