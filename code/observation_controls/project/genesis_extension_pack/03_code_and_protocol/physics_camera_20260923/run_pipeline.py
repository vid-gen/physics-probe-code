"""可恢复的串行队列：全量渲染→B→L→固定头评价→核对与报告。"""
from camera_common import *
import subprocess,traceback,fcntl

def main():
    log=ROOT/'logs';log.mkdir(exist_ok=True)
    with (ROOT/'pipeline.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stages=[('render',['render.py'],'render_complete.json'),('B',['extract.py','--model','B'],'feature_complete_B.json'),
                ('L',['extract.py','--model','L'],'feature_complete_L.json'),('evaluate',['evaluate.py'],'evaluation_complete.json'),
                ('report',['report.py'],'final_audit.json')]
        try:
            for name,args,done in stages:
                if (ROOT/'results'/done).exists() and read(ROOT/'results'/done)['status']=='passed':continue
                state('launch_'+name)
                with (log/(name+'.log')).open('a',buffering=1) as output:
                    subprocess.run([sys.executable,'-u',*args],cwd=ROOT,stdout=output,stderr=subprocess.STDOUT,check=True)
            dump(ROOT/'job_state.json',dict(status='complete',updated_unix=time.time()))
        except Exception as exc:
            dump(ROOT/'job_state.json',dict(status='failed',stage=name,error=str(exc),traceback=traceback.format_exc(),updated_unix=time.time()))
            raise

if __name__=='__main__':main()
