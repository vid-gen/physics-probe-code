"""an earlier pipeline stage: run B's venc Genesis extractor (paper_runs_20261105/base_pipeline/venc_code/exp_genesis/extract/extract_genesis.py, imported
read-only) on the Genesis main set with the observation window of P_WIN (pstore patches data.load_manifest before gdata builds
its rows, so encoder_source_indices = rint(linspace(0, prefix-1, 32)) = 0..31 for w32).
usage: P_WIN=w32 python -B venc_win.py --ckpt vjepa21_vitl --dataset main --modes ordered --out-root T4/features/genesis_main/w32/venc_e0
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pstore

EXT = os.path.join(os.environ.get('DATA_ROOT', '.'), 'paper_runs_20261105/base_pipeline/venc_code/exp_genesis/extract')
sys.path.insert(0, EXT)
import gdata as G

assert G.D is pstore.D and G.D.load_manifest is pstore.load_manifest_P
import extract_genesis as E

assert E.G is G
if __name__ == '__main__':
    E.main()
