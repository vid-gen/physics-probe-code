"""(Original non-English docstring omitted in the public release.)"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='2'
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
import hashlib,importlib.util,json,sys,time
from datetime import datetime
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
DATA=Path((os.environ.get('DATA_ROOT', '<DATA_ROOT>') + '/original_projects/physics_direction_freshholdout_20260918'))
SOURCE=ROOT.parent/'physics_clearcontrast_20260918'
SOURCE_DATA=Path((os.environ.get('DATA_ROOT', '<DATA_ROOT>') + '/original_projects/physics_clearcontrast_20260918'))
OLDER_DATA=Path((os.environ.get('DATA_ROOT', '<DATA_ROOT>') + '/original_projects/physics_highcontrast_20260917'))
RELATION=ROOT.parent/'physics_relations_clear_20260918'
OLD=ROOT.parent/'genesis_physics_probe_20260828'
GEN=Path((os.environ.get('DATA_ROOT', '<DATA_ROOT>') + '/original_projects/genesis_physics_probe_20260828'))
CORE=OLD/'scripts/experiment_20260910_native.py'
MODEL=GEN/'models/vjepa2_1_vitl_dist_vitG_384.pt'
SEEDS=[91801,91802,91803];TASKS=['direction'];FPS=32;DT=1/256;RES=384
DEADLINE=datetime.fromisoformat('2026-09-18T01:00:00+00:00').timestamp()

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(8<<20),b''):digest.update(part)
    return digest.hexdigest()

def dump(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(p)

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,str(path));m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m);return m

def source_module(name):
    assert name in ['generate','extract','labels','feature_integrity','probe_math']
    verify_sources(include_model=False)
    if name=='extract':module('feature_integrity',SOURCE/'feature_integrity.py')
    m=module('fresh18_source_'+name,SOURCE/(name+'.py'))
    if hasattr(m,'ROOT'):assert m.ROOT==ROOT
    if hasattr(m,'DATA'):assert m.DATA==DATA
    return m

def rows():return json.loads((ROOT/'view_plan.json').read_text())
def deadline_reached():return time.time()>=DEADLINE
def status(stage,**kwargs):dump(ROOT/'job_state.json',dict(status='running',stage=stage,updated_unix=time.time(),**kwargs))

def verify_sources(include_model=False):
    lock=json.loads((ROOT/'source_heads.lock.json').read_text())
    return lock
