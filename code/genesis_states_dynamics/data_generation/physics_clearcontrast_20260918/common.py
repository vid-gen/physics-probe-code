"""Independent experiment root of the 2026-09-18 collection; generated data, caches and readout results are never written back to older data sets."""
import os
for _name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[_name]='2'
from pathlib import Path
import hashlib, importlib.util, json, sys, time
ROOT=Path((os.environ.get('OUTPUT_ROOT', '<OUTPUT_ROOT>') + '/original_work/physics_clearcontrast_20260918'))
DATA=Path((os.environ.get('DATA_ROOT', '<DATA_ROOT>') + '/original_projects/physics_clearcontrast_20260918'))
OLD=Path((os.environ.get('OUTPUT_ROOT', '<OUTPUT_ROOT>') + '/original_work/genesis_physics_probe_20260828'))
GEN=Path((os.environ.get('DATA_ROOT', '<DATA_ROOT>') + '/original_projects/genesis_physics_probe_20260828'))
SEEDS=[91801,91802,91803]
FPS=32; DT=1/256; RES=384
TASKS=['mass','force','friction','gravity','rotation','contact','kinematics','acceleration','direction']
DEADLINE_UTC='2026-09-18T01:00:00+00:00'

def dump(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(p)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,str(path));m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m);return m
def status(stage,**kw):dump(ROOT/'job_state.json',dict(status='running',stage=stage,updated_unix=time.time(),**kw))
def deadline_reached():
    from datetime import datetime,timezone
    return datetime.now(timezone.utc)>=datetime.fromisoformat(DEADLINE_UTC)
