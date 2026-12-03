"""后台任务保留日志和PID，不改变系统设置。"""
from camera_common import *
import subprocess

if __name__=='__main__':
    pidfile=ROOT/'pipeline_pid.json'
    if pidfile.exists():
        old=read(pidfile)['pid']
        try:os.kill(old,0)
        except ProcessLookupError:pass
        else:raise RuntimeError(f'已存在进程 {old}，先检查，禁止重复启动')
    (ROOT/'logs').mkdir(exist_ok=True)
    with (ROOT/'logs/pipeline.log').open('a') as log:
        p=subprocess.Popen([sys.executable,'-u',str(ROOT/'run_pipeline.py')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    dump(pidfile,dict(pid=p.pid,started_unix=time.time()));print(json.dumps(read(pidfile)),flush=True)
