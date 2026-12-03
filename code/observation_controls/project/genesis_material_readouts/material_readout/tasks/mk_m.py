"""Plan Genesis material tasks; queue writes are exclusively via the existing mktask.sh.
Default is dry run. Full includes the deterministic anchor plan so every dependency is
already present or earlier in this batch. Existing failed/cancelled tasks are preserved.
"""
from __future__ import annotations
import argparse
import json
import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

T6 = Path(__file__).resolve().parents[2]
ROOT = T6.parent
T5 = ROOT / 'reverse_view_and_material_controls'
QUEUE = T5 / 'queue'
EX = T6 / 'material_readout/extract'
RO = T6 / 'material_readout/readout'
TASKS = T6 / 'material_readout/tasks'
RES = T6 / 'results/genesis_material/per_model'
MODELS = ('dinov3_vitl16', 'vjepa21_vitl', 'qwen3vl_8b_vis', 'ltx25_22b', 'vggt_1b', 'cosmos25_2b')
SETS = ('orig', 'yaw35', 'elev15', 'box', 'cylinder')
CONDS = ('normal', 'static', 'terminal', 'shuffle', 'reverse', 'yaw35', 'elev15', 'box', 'cylinder')
STATES = ('pending', 'running', 'done', 'failed', 'cancelled')
LAYERS = dict(dinov3_vitl16=24,vjepa21_vitl=24,qwen3vl_8b_vis=27,ltx25_22b=48,vggt_1b=25,cosmos25_2b=28)
READOUT_SECONDS_PER_LAYER_SPLIT = 21.0
q = shlex.quote

@dataclass
class Task:
    name: str
    gpu: int
    host: int
    command: str
    after: list[str] = field(default_factory=list)
    markers: list[str] = field(default_factory=list)
    minutes: float = 0
    @property
    def header(self):
        return '\n'.join(([f'# AFTER_TASK={",".join(self.after)}'] if self.after else []) +
                         ([f'# DEPENDS={";".join(self.markers)}'] if self.markers else []))
    def render(self):
        return f'#!/bin/bash\n# GPU_MEM_GB={self.gpu}\n# HOST_MEM_GB={self.host}\n# OWNER=Y\n{self.header}\nset -euo pipefail\n{self.command}\n'

def shell(cmd, cwd, env='diffusion_encoder'):
    return '\n'.join(['set -euo pipefail', 'export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2',
        'source ~/miniforge3/etc/profile.d/conda.sh', f'conda activate {q(env)}', f'cd {q(str(cwd))}', cmd])

def extractor(model, dataset, anchor=False):
    win = 'w33' if model in ('ltx25_22b', 'cosmos25_2b') else 'w32'
    prefix = f'export M_SET={dataset} M_WIN={win}; '
    marker = 'anc-extract' if anchor else f'extract-{dataset}'
    jobs=[]
    def add(tail,g,h,cmd,env,mins):
        name=f'0_material_{model}_{"NOLOCAL" if model in ("ltx25_22b","vggt_1b") else "LOCALOK"}_{marker}{tail}'
        mw=f'{q(str(T5 / "bin/memwatch.sh"))} {q(name)} '
        jobs.append(Task(name,g,h,shell(prefix+mw+cmd,EX,env),minutes=mins))
    count = 128 if anchor else 288
    if model in ('dinov3_vitl16','vggt_1b'):
        shards = 1 if model=='dinov3_vitl16' else 3
        for k in range(shards):
            add(f'-s{k}of{shards}',7 if shards==1 else 25,3 if shards==1 else 8,
                f'python -I perframe_m.py --model {model} --shard {k}/{shards}', 'diffusion_encoder', count*(16/420 if shards==1 else 81/420)/shards)
    elif model in ('vjepa21_vitl','qwen3vl_8b_vis'):
        modes='ordered' if anchor or dataset!='orig' else 'ordered,static,terminal,shuffle,reverse'
        add('',2 if model=='vjepa21_vitl' else 3,3 if model=='vjepa21_vitl' else 5,
            f'python -B venc_m.py --ckpt {model} --dataset main --tasks {"friction" if anchor else "material"} --modes {modes} --shard 0/1 --out-root {q(str(T6 / "features/genesis_mat" / dataset / "w32/venc"))}',
            'vjepa_probe',count*(len(modes.split(',')))*0.025)
    else:
        groups=[('e0','ordered')]
        if not anchor and dataset=='orig': groups += [('e12','static,terminal,shuffle'),('rv','reverse')]
        for grp,modes in groups:
            shards=1 if anchor or model=='cosmos25_2b' else 2
            for k in range(shards):
                if model=='ltx25_22b':
                    cmd=f'python run_ltx_genesis_M.py --group {grp} --modes {modes} --sigma selected --shard {k}/{shards}'
                    env,g,h='ltx25_probe',31,60
                else:
                    cmd=f'python -I extract_cosmos_M.py --model {model} --group {grp} --modes {modes} --sigmas selected --shard {k}/{shards}'
                    env,g,h='cosmos_probe',17,6
                add(f'-{grp}-s{k}of{shards}',g,h,cmd,env,count*len(modes.split(','))*(0.12 if model=='ltx25_22b' else 2.3/60)/shards)
    return jobs

def make_plan(stage, models=MODELS):
    tasks=[]
    anchors={}
    for model in models:
        ext=extractor(model,'anchor_friction',True)
        tasks.extend(ext)
        anc=f'1_material_{model}_{"NOLOCAL" if model=="ltx25_22b" else "LOCALOK"}_anchor'
        tasks.append(Task(anc,3,4,shell(f'python -I m_tc.py --model {model} --stage anchor',RO),[e.name for e in ext],minutes=LAYERS[model]*3*READOUT_SECONDS_PER_LAYER_SPLIT/60*1.5))
        anchors[model]=anc
    if stage=='anchor': return tasks
    for model in models:
        ex=[]
        for dataset in SETS:
            es=extractor(model,dataset)
            for e in es: e.after=[anchors[model]]
            tasks.extend(es)
            ex.extend(e.name for e in es)
            if dataset=='orig' and model in ('dinov3_vitl16','vggt_1b'):
                name=f'0_material_{model}_{"NOLOCAL" if model=="vggt_1b" else "LOCALOK"}_reverse-check'
                tasks.append(Task(name,7 if model=='dinov3_vitl16' else 25,3 if model=='dinov3_vitl16' else 8,
                    shell(f'export M_SET=orig M_WIN=w32; python -I perframe_m.py --model {model} --shard 0/1 --reverse-check 4',EX),
                    [anchors[model]]+[e.name for e in es],minutes=1))
                ex.append(name)
        chk=f'1_material_{model}_{"NOLOCAL" if model=="ltx25_22b" else "LOCALOK"}_check'
        tasks.append(Task(chk,0,4,shell(f'python -I m_tc.py --model {model} --stage check',RO),ex))
        runs=[]
        for cond in CONDS:
            name=f'1_material_{model}_{"NOLOCAL" if model=="ltx25_22b" else "LOCALOK"}_run-{cond}'
            tasks.append(Task(name,3,4,shell(f'python -I m_tc.py --model {model} --stage run --cond {cond}',RO),[anchors[model],chk],minutes=LAYERS[model]*3*READOUT_SECONDS_PER_LAYER_SPLIT/60))
            runs.append(name)
        fixed=f'1_material_{model}_{"NOLOCAL" if model=="ltx25_22b" else "LOCALOK"}_fixed'
        tasks.append(Task(fixed,1,3,shell(f'python -I m_tc.py --model {model} --stage fixed',RO),[anchors[model]]+runs,minutes=2))
        markers=[str(RES/model/'anchor/ANCHOR_OK')]+[str(RES/model/c/'HEADS_VERIFIED') for c in CONDS]+[str(RES/model/'FIXED_DONE')]
        tasks.append(Task(f'9_CLEAN_material_{model}'+('_NOLOCAL' if model=='ltx25_22b' else ''),0,1,shell(f'python -I {q(str(TASKS / "clean_model.py"))} --model {model}',T6,'base'),[anchors[model],chk]+runs+[fixed],markers))
    manifest=TASKS/'ALL_material_TASKS.txt'
    tasks.append(Task('9_material_zfinish',0,4,shell(f'bash {q(str(TASKS / "m_finish.sh"))} {q(str(manifest))}',T6),minutes=2))
    return tasks

def validate(tasks):
    seen=set()
    for t in tasks:
        assert 'material' in t.name and 'GENSIM' not in t.name
        assert t.name not in seen, f'duplicate name {t.name}'
        for dep in t.after:
            assert dep in seen or any((QUEUE/s/f'{dep}.sh').exists() for s in STATES), f'{t.name}: unknown dependency {dep}'
        seen.add(t.name)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',choices=['anchor','full'],required=True)
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--dry-run',action='store_true')
    mode.add_argument('--submit',action='store_true')
    ap.add_argument('--output',type=Path)
    ap.add_argument('--models',default=','.join(MODELS))
    args=ap.parse_args()
    models=tuple(args.models.split(','))
    assert models and set(models)<=set(MODELS)
    plan=make_plan(args.stage,models)
    validate(plan)
    if args.submit and args.stage=='full':
        if set(models)!=set(MODELS): raise SystemExit('Full submission requires all six models; model subsets are for dry runs.')
        manifest=ROOT/'genesis_material_pack/02_labels_and_splits/manifest_material.json'
        if not manifest.exists(): raise SystemExit('Full submission refused: material manifest is absent; use --dry-run.')
    output=args.output or TASKS/f'dryrun_{args.stage}.txt'
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text('\n'.join(f'### {t.name}\n{t.render()}' for t in plan))
    manifest_path=TASKS/('ALL_material_TASKS.txt' if args.stage=='full' else 'ANCHOR_material_TASKS.txt')
    if args.submit:
        manifest_path.write_text('\n'.join(t.name for t in plan if t.name!='9_material_zfinish')+'\n')
        for t in plan:
            if any((QUEUE/s/f'{t.name}.sh').exists() for s in STATES):
                print('preserved existing:',t.name)
                continue
            subprocess.run(['bash',str(T5/'bin/mktask.sh'),'Y',t.name,str(t.gpu),str(t.host),t.header,t.command],check=True)
    mins=sum(t.minutes for t in plan if t.gpu)
    meta={'stage':args.stage,'tasks':len(plan),'estimated_gpu_hours':round(mins/60,2),'estimate_note':'累计GPU任务时长粗估，非墙钟：DINO历史2.29秒/条、Cosmos2.3秒/条；MLP完整冒烟均值上取整21秒/层/划分，锚点含重复验证加50%；LTX、新数据吞吐和排队仍不确定。','submitted':args.submit,'names':[t.name for t in plan]}
    output.with_suffix('.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in meta.items() if k!='names'},ensure_ascii=False))

if __name__=='__main__': main()
