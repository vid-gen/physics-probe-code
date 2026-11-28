"""an earlier pipeline stage: run B's venc Genesis extractor (paper_runs_20261105/base_pipeline/venc_code/exp_genesis/extract/extract_genesis.py, imported
read-only) with vstore's window (V_WIN) and view (V_VIEW) -- the night round's temporal_controls/extract/venc_win.py with pstore -> vstore.
Use V_TASKS= (empty: gdata asserts all 1332 rows) and the extractor's --tasks option.
usage: V_WIN=w32 V_VIEW=yaw35 V_TASKS= python -B venc_v.py --ckpt vjepa21_vitl --dataset main --tasks mass,friction,kinematics
       --modes ordered --out-root T5/features/genesis_rv/yaw35/w32/venc
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vstore

EXT = os.path.join(os.environ.get('DATA_ROOT', '.'), 'paper_runs_20261105/base_pipeline/venc_code/exp_genesis/extract')
sys.path.insert(0, EXT)
import gdata as G

assert G.D is vstore.D and G.D.load_manifest is vstore.load_manifest_V and G.D.episode_dir is vstore.episode_dir_V
import extract_genesis as E

assert E.G is G
if __name__ == '__main__':
    E.main()
