#!/usr/bin/env python
"""an earlier pipeline stage: P's per-frame extractor (T4/temporal_controls/extract/perframe.py, imported read-only) on Q's datasets.
DINOv3-L / VGGT-1B encode every frame on its own, so frames 0..32 are stored once per video ((33, L, D) target-pooled) and
every time-pooled condition is a frame-index average (ordered w32 = mean of frames 0..31; repeated first = frame 0; repeated
last = frame 31; two-frame-block shuffle = same frames as ordered).
usage: Q_DATASET=shape|spins python -I q_perframe.py --model dinov3_vitl16|vggt_1b --shard k/n
Output T4/features/Q_<dataset>/perframe/<model>_frame/<episode_id>.npz
"""
import os
import sys
from pathlib import Path

os.environ.setdefault('Q_WIN', 'w33')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qstore

sys.path.insert(0, os.path.join(os.environ.get('DATA_ROOT', '.'), 'temporal_and_shape_controls/temporal_controls/extract'))
import perframe as PF

assert PF.D is qstore.D and PF.D.load_manifest is qstore.load_manifest_Q
PF.OUT = qstore.T4 / 'features' / f'Q_{qstore.DATASET}' / 'perframe'
if __name__ == '__main__':
    PF.main()
