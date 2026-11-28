"""Frozen IntPhys manifest/splits interface. Label 0=possible, 1=impossible.

Main and dev are training/evaluation data; Debug is rerender-only. IntPhys2
CV groups are game_name|env|Difficulty, dev groups are block|scene.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Iterator
import pandas as pd
import os
ROOT=Path(os.environ.get('DATA_ROOT','.'))
MANIFEST_DIR=Path(os.environ.get('INTPHYS_MANIFEST_DIR', str(Path(__file__).resolve().parents[6]/'manifests/events_physion_depth/intphys')))
MANIFEST_PATH=MANIFEST_DIR/'intphys_manifest_v1.csv'
SPLITS_PATH=MANIFEST_DIR/'intphys_splits_v1.json'
FRAMES_DIR=ROOT/'intphys_frames'
INTERFACE_READY=MANIFEST_DIR/'INTERFACE_READY'
DATASETS=('intphys_dev','intphys2')
COLUMNS=['clip_id','dataset','subset','law','scene_id','quad_id','variant','label','group_key','difficulty','camera','occluder','env','game_name','src_path','n_frames_src','fps_src','w','h','in_train','file_bytes','dup_name_in_main']

def load_manifest(path: str | Path=MANIFEST_PATH, dataset: str | None=None) -> pd.DataFrame:
    """Load all manifest rows, preserving metadata strings and parsing in_train as bool.

    Optional dataset filter accepts intphys_dev or intphys2. fps_src is NaN for
    dev because its PNG sequence frame rate is unknown. Debug remains included.
    """
    df=pd.read_csv(path,dtype=str,keep_default_na=False)
    for col in ('label','n_frames_src','w','h','file_bytes','dup_name_in_main'):
        if col in df: df[col]=df[col].astype(int)
    flags=df.in_train.str.lower()
    if not flags.isin(['true','false','1','0']).all(): raise ValueError('Invalid in_train boolean')
    df['in_train']=flags.isin(['true','1'])
    df['fps_src']=pd.to_numeric(df.fps_src,errors='coerce')
    if dataset is not None:
        if dataset not in DATASETS: raise ValueError(dataset)
        df=df[df.dataset==dataset].reset_index(drop=True)
    return df

def load_splits(path: str | Path=SPLITS_PATH) -> dict:
    """Load frozen {meta, splits} dict; each named split has fold/train/test/dist.

    Names: <dataset>/sgkf5_seed{0,1,2}, <dataset>/loco_<law>, intphys2/template5.
    Only in_train rows occur. LOCO may share group_key across train and test.
    """
    return json.loads(Path(path).read_text())

def get_folds(split_name: str,path: str | Path=SPLITS_PATH) -> list[dict]:
    """Return train/test clip lists and distributions for the named split."""
    return load_splits(path)['splits'][split_name]

def iter_clips(dataset: str | None=None, in_train: bool | None=True, *, shard: int | None=None,
               n_shards: int=4,path: str | Path=MANIFEST_PATH) -> Iterator[dict]:
    """Yield clip records. Default is 1372 training clips; None includes all 1432.

    in_train=False selects Debug. Optional contiguous sharding is performed after
    dataset/training filtering, and shard indices are zero based.
    """
    df=load_manifest(path,dataset)
    if in_train is not None: df=df[df.in_train==in_train]
    if shard is not None:
        if n_shards<1 or not 0<=shard<n_shards: raise ValueError('Invalid shard')
        n=len(df); df=df.iloc[shard*n//n_shards:(shard+1)*n//n_shards]
    yield from df.to_dict('records')

def check_interface_ready() -> str:
    """Return manifest MD5 after checking that the published ready marker matches."""
    md5=hashlib.md5(MANIFEST_PATH.read_bytes()).hexdigest()
    if INTERFACE_READY.read_text().split()[0]!=md5: raise RuntimeError('Manifest MD5 differs from INTERFACE_READY')
    return md5
