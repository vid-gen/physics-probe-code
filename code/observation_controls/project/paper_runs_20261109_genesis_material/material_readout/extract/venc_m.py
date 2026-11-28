"""Unmodified venc encoder/pooling, adapted to material records and feature root.

M_WIN=w32 M_SET=orig python venc_m.py --ckpt vjepa21_vitl --dataset main
  --tasks material --modes ordered,static,terminal,shuffle,reverse [--limit N]
For the regression anchor use M_SET=anchor_friction --tasks friction.
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mstore

EXT = mstore.ROOT / 'paper_runs_20261105/base_pipeline/venc_code/exp_genesis/extract'
sys.path.insert(0, str(EXT))
import gdata as G

assert G.D is mstore.D


def samples_material(dataset):
    assert dataset == 'main', 'material adapter uses --dataset main only'
    rows = G._main_rows()
    assert len({r['sample_id'] for r in rows}) == len(rows)
    assert all(r['encoder_source_indices'] == G.D.sample_indices(r['prefix_frames']).tolist() for r in rows)
    return rows


G.samples = samples_material
G.DATASETS = ('main',)
import extract_genesis as E

E.OUT_ROOT = mstore.FEAT / 'venc'
assert E.G is G
if __name__ == '__main__':
    E.main()
