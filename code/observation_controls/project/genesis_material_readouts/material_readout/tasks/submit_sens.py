"""Submit the six isolated sensitivity jobs, table job, then replace cleanup gates.
No Slurm calls; only the existing mktask interface creates new queue entries.
"""
from pathlib import Path
import argparse
import json
import re
import shlex
import shutil
import subprocess
import os

T6=Path(__file__).resolve().parents[2]
T5=T6.parent/'reverse_view_and_material_controls'
Q=T5/'queue'
MODELS=('dinov3_vitl16','vjepa21_vitl','qwen3vl_8b_vis','ltx25_22b','vggt_1b','cosmos25_2b')
STATES=('pending','running','done','failed','cancelled')
TABLE='9_material_sens-cyl-drop11_table'
EXCLUDE='4,6,12,15,22,23,28,38,41,43,47'
OUT=T6/'results/genesis_material/sensitivity_cylinder_drop11'
EVIDENCE=T6/'tasks/S1'

def locate(name):
    matches=[Q/s/(name+'.sh') for s in STATES if (Q/s/(name+'.sh')).is_file()]
    if len(matches)!=1: raise RuntimeError(f'{name}: expected one queue entry: {matches}')
    return matches[0]

def head(text,key):
    vals=re.findall(r'^# '+re.escape(key)+r'=(.*)$',text,re.M)
    if len(vals)!=1: raise RuntimeError(f'Expected one {key} header')
    return vals[0]

def plans():
    jobs=[]
    for model in MODELS:
        tag='NOLOCAL' if model=='ltx25_22b' else 'LOCALOK'
        prefix=f'1_material_{model}_{tag}_'
        run,fixed=prefix+'run-cylinder',prefix+'fixed'
        rp,fp=locate(run),locate(fixed)
        if any(p.parent.name in ('failed','cancelled') for p in (rp,fp)):
            raise RuntimeError(f'Failed dependency for {model}')
        text=rp.read_text()
        command=text[text.index('set -uo pipefail'):]
        needle=f'python -I m_tc.py --model {model} --stage run --cond cylinder'
        assert command.count(needle)==1 and 'OMP_NUM_THREADS=2' in command
        command=command.replace(needle,f'python -I m_sens.py --model {model} --cond cylinder --exclude-groups {EXCLUDE} --out {shlex.quote(str(OUT))} --self-check')
        clean=f'9_CLEAN_material_{model}'+('_NOLOCAL' if model=='ltx25_22b' else '')
        cp=Q/'pending'/(clean+'.sh')
        if not cp.is_file(): raise RuntimeError(f'URGENT: cleanup is no longer pending: {clean}')
        ct=cp.read_text()
        assert 'sens_gate' in ct or prefix+'sens-cyl-drop11' in head(ct,'AFTER_TASK')
        jobs.append(dict(model=model,name=prefix+'sens-cyl-drop11',gpu=head(text,'GPU_MEM_GB'),host=head(text,'HOST_MEM_GB'),
                         after=[fixed,run],command=command,cleanup=clean,run_source=str(rp),conda=head_env(command)))
    cmd='\n'.join(['set -euo pipefail','export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2',
                    'source ~/miniforge3/etc/profile.d/conda.sh','conda activate diffusion_encoder',
                    'python -I '+shlex.quote(str(T6/'material_readout/tasks/sens_table.py'))])
    jobs.append(dict(name=TABLE,gpu='0',host='1',after=[j['name'] for j in jobs],command=cmd))
    return jobs

def head_env(command):
    return re.search(r'^conda activate (.+)$',command,re.M).group(1)

def submit(jobs):
    for script in ('material_readout/readout/m_sens.py','material_readout/tasks/sens_table.py'):
        assert (T6/script).is_file(), script
    for job in jobs:
        for dep in job['after']: locate(dep)
        existing=[Q/s/(job['name']+'.sh') for s in STATES if (Q/s/(job['name']+'.sh')).exists()]
        if existing:
            text=locate(job['name']).read_text()
            assert head(text,'AFTER_TASK')==','.join(job['after'])
            assert job['command'].strip() in text
            if existing[0].parent.name in ('failed','cancelled'): raise RuntimeError(f'Existing failed task: {existing[0]}')
        else:
            subprocess.run(['bash',str(T5/'bin/mktask.sh'),'Y',job['name'],job['gpu'],job['host'],
                            '# AFTER_TASK='+','.join(job['after']),job['command']],check=True)
        locate(job['name'])
    checks=[]
    for job in jobs[:-1]:
        p=Q/'pending'/(job['cleanup']+'.sh')
        if not p.is_file(): raise RuntimeError(f'URGENT: cleanup is no longer pending: {p}')
        before=p.read_bytes()
        tmp=Q/'tmp'/(job['cleanup']+'.sens-update.sh')
        shutil.copy2(p,tmp)
        text=tmp.read_text()
        deps=head(text,'AFTER_TASK').split(',')
        for dep in (job['name'],TABLE):
            locate(dep)
            if dep not in deps: deps.append(dep)
        text=re.sub(r'^# AFTER_TASK=.*$', '# AFTER_TASK='+','.join(deps),text,flags=re.M)
        gate=f'# AFTER={T6}/material_readout/tasks/sens_gate/GATE_{job["model"]}'
        lines=text.splitlines(keepends=True)
        text=''.join(line for line in lines if line.rstrip('\n')!=gate)
        assert 'sens_gate' not in text
        tmp.write_text(text)
        if not p.is_file() or p.read_bytes()!=before:
            raise RuntimeError(f'URGENT: cleanup moved/changed before atomic replacement: {p}')
        os.replace(tmp,p)
        after=p.read_text()
        assert job['name'] in head(after,'AFTER_TASK').split(',') and TABLE in head(after,'AFTER_TASK').split(',')
        assert 'sens_gate' not in after
        strip=lambda s:[l for l in s.splitlines() if not l.startswith('# AFTER_TASK=') and l!=gate]
        assert strip(before.decode())==strip(after)
        checks.append(dict(model=job['model'],cleanup=str(p),after_task=head(after,'AFTER_TASK').split(','),gate_removed=True,other_lines_unchanged=True))
        (EVIDENCE/'cleanup_checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n')
    return checks

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--submit',action='store_true');a=ap.parse_args()
    try:
        jobs=plans()
        (EVIDENCE/'queue_plan.json').write_text(json.dumps(jobs,ensure_ascii=False,indent=2)+'\n')
        if a.submit: submit(jobs)
        print(json.dumps(dict(submitted=a.submit,names=[j['name'] for j in jobs]),ensure_ascii=False))
    except Exception as exc:
        p=EVIDENCE/'report.md'
        p.write_text('Note: task submission / cleanup-gate switch did not complete; check the cleanup gate. Error: '+str(exc)+'\n'+p.read_text())
        raise
if __name__=='__main__':main()
