"""Delete only this model's material feature directories after all durable checks pass."""
from __future__ import annotations
import argparse
import datetime as dt
import json
import shutil
from pathlib import Path

T6=Path(__file__).resolve().parents[2]
MODELS=('dinov3_vitl16','vjepa21_vitl','qwen3vl_8b_vis','ltx25_22b','vggt_1b','cosmos25_2b')
CONDS=('normal','static','terminal','shuffle','reverse','yaw35','elev15','box','cylinder')
SETS=('orig','yaw35','elev15','box','cylinder','anchor_friction')

def cleanup(model,dry_run=False):
    feat=T6/'features'
    root=feat/'genesis_mat'
    result=T6/'results/genesis_material/per_model'/model
    markers=[result/'anchor/ANCHOR_OK']+[result/c/'HEADS_VERIFIED' for c in CONDS]+[result/'FIXED_DONE']
    missing=[str(p) for p in markers if not p.is_file()]
    if missing: raise RuntimeError('Missing completion markers: '+', '.join(missing))
    if (result/'anchor/ANCHOR_FAIL').exists(): raise RuntimeError('ANCHOR_FAIL remains; refusing cleanup')
    targets=[]
    for dataset in SETS:
        rel=Path(dataset)/('perframe'/Path(model+'_frame') if model in ('dinov3_vitl16','vggt_1b') else
             Path('w32/venc')/model if model in ('vjepa21_vitl','qwen3vl_8b_vis') else Path('w33/store')/model)
        target=root/rel
        for part in [target,*target.parents]:
            if part==T6: break
            if part.is_symlink(): raise RuntimeError(f'Symlink refused: {part}')
        if not target.exists(): continue
        resolved=target.resolve(strict=True)
        if not resolved.is_relative_to(feat.resolve()) or resolved==feat.resolve(): raise RuntimeError(f'Outside features: {target}')
        if not target.is_dir(): raise RuntimeError(f'Not a directory: {target}')
        for p in target.rglob('*'):
            if p.is_symlink(): raise RuntimeError(f'Symlink refused: {p}')
            if p.is_file() and p.suffix.lower() in ('.safetensors','.pth','.ckpt','.bin'): raise RuntimeError(f'Weight-like file refused: {p}')
        targets.append(target)
    for target in targets:
        files=[p for p in target.rglob('*') if p.is_file()]
        row=dict(time=dt.datetime.now().isoformat(),model=model,path=str(target),files=len(files),bytes=sum(p.stat().st_size for p in files),markers=[str(p) for p in markers])
        if not dry_run:
            shutil.rmtree(target)
            with (T6/'deletion_log.txt').open('a') as f: f.write(json.dumps(row,ensure_ascii=False)+'\n')
        print(('WOULD_DELETE ' if dry_run else 'DELETED ')+json.dumps(row,ensure_ascii=False))
    return targets

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=MODELS,required=True)
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    cleanup(a.model,a.dry_run)
