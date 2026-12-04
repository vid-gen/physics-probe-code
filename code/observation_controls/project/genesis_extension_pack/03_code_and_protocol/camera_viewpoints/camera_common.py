"""新机位只读旧物理状态和锁定头；新视频、特征和评分全部独立保存。"""
import os
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='2'
import sys, json, time, hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parents[2]/'genesis_controlled_pack'/'03_code_and_protocol'/'base_large_comparison'
sys.path.insert(0,str(PARENT))
import experiment_common as C
import numpy as np
R=C.R;M=C.M;SEEDS=C.SEEDS
DATA=Path(os.environ.get('DATA_ROOT', '.'), 'camera_viewpoints')
VIEWS=['yaw35','elev15'];MODES=['ordered','terminal','global']
dump=C.dump;read=C.read;sha=C.sha;load_module=C.load_module

def camera_configs(row):
    gen=load_module('cam23_generator_geometry',C.SOURCE/'generate.py')
    original=gen.camera(row);p=np.array(original['pos']);look=np.array(original['lookat'])
    ray=p-look;distance=np.linalg.norm(ray);yaw=np.arctan2(ray[1],ray[0]);elevation=np.arctan2(ray[2],np.linalg.norm(ray[:2]))
    result={'original':dict(original)}
    for name,dy,de in [('yaw35',35.,0.),('elev15',0.,15.)]:
        yy=yaw+np.deg2rad(dy);ee=elevation+np.deg2rad(de);assert ee<np.deg2rad(85)
        new=look+distance*np.array([np.cos(ee)*np.cos(yy),np.cos(ee)*np.sin(yy),np.sin(ee)])
        result[name]=dict(pos=new.tolist(),lookat=look.tolist(),fov=original['fov'],
                          yaw_change_deg=dy,elevation_change_deg=de,distance=float(distance))
    return result
def records():
    return read(ROOT/'manifest.json')

def main_episode(row):
    main_root = Path(os.environ.get('GENESIS_DATA_ROOT', Path('data') / 'genesis'))
    return main_root / 'main' / 'data' / row['task'] / row['episode_id']
def state(stage,**kw):dump(ROOT/'job_state.json',dict(status='running',stage=stage,updated_unix=time.time(),**kw))
def ep_path(row,view):return DATA/'episodes'/view/row['episode_id']
def feature_path(model,row,view):return DATA/'features'/model/view/(row['episode_id']+'.npz')
def states_path(row):
    return main_episode(row) / 'states.npz'
