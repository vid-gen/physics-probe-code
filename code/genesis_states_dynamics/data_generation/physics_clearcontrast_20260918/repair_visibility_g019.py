"""Pre-scoring visibility repair: archive the failed output without lowering the threshold and without reading any model score."""
from common import *
import shutil
from PIL import Image, ImageDraw
import imageio.v2 as imageio
import numpy as np

ARCHIVE=ROOT/'pretraining_visibility_g019_0613'

def preview(label):
    out=ROOT/'examples';out.mkdir(exist_ok=True)
    clips=[]
    sheet=Image.new('RGB',(1280,576),'white');draw=ImageDraw.Draw(sheet)
    for j,b in enumerate([0,3]):
        path=DATA/'episodes'/f'clear18_acceleration_g019_b{b}_camera_a_blue/video.npz'
        with np.load(path) as z:rgb=z['rgb']
        clips.append(rgb)
        for k,f in enumerate(np.rint(np.linspace(0,len(rgb)-1,5)).astype(int)):
            sheet.paste(Image.fromarray(rgb[f]).resize((256,256)),(k*256,j*288+30))
            draw.text((k*256+5,j*288+9),f'{label} g019 b{b} t={f/FPS:.2f}s',fill='black')
    sheet.save(out/f'acceleration_g019_{label}.png')
    imageio.mimwrite(out/f'acceleration_g019_{label}.mp4',np.concatenate(clips,axis=2),fps=FPS,codec='libx264',quality=8,ffmpeg_params=['-threads','1'])

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--preview-after',action='store_true');a=ap.parse_args()
    if a.preview_after:preview('after');return
    assert not ARCHIVE.exists(),'修复只能执行一次；禁止重复迁移或掩盖失败产物'
    audit=json.loads((ROOT/'results/data_audit.json').read_text())
    assert audit['issues']==['clear18_acceleration_g019:加速度强弱差异不足28像素']
    assert not (ROOT/'results/readouts').exists(),'不能在已看正式分数之后更改数据'
    assert not (ROOT/'results/feature_complete.json').exists()
    features=sorted((DATA/'features').glob('*.npz'))
    assert len(features)==2 and all('mass_g000' in p.name for p in features)
    ARCHIVE.mkdir();preview('before')
    previous=json.loads((ROOT/'plan.json').read_text())
    from plan import make_plan
    revised=make_plan()
    changed=[(old,new) for old,new in zip(previous,revised) if old!=new]
    assert len(changed)==4
    assert all(old['group']=='clear18_acceleration_g019' and
               {k for k in old if old[k]!=new[k]}=={'force_direction'} for old,new in changed)
    for name in ['plan.json','view_plan.json','counts.json','pipeline.log','data_audit.log']:
        shutil.copy2(ROOT/name,ARCHIVE/name)
    for name in ['data_audit.json','smoke_audit.json','feature_protocol.json','future_isolation.json','feature_smoke.json','feature_state.json']:
        path=ROOT/'results'/name
        if path.exists():path.rename(ARCHIVE/name)
    rgb=ROOT/'results/rgb_baseline'
    if rgb.exists():
        assert not (rgb/'training_protocol.json').exists()
        rgb.rename(ARCHIVE/'rgb_baseline')
    data_archive=DATA/'pretraining_visibility_g019_0613';data_archive.mkdir(exist_ok=False)
    for base in ['physics','episodes','features']:(data_archive/base).mkdir()
    for old,new in changed:
        tid=old['trajectory_id']
        for base,leaf in [('physics',tid),('episodes',tid+'_camera_a_blue')]:
            src=DATA/base/leaf;dest=data_archive/base/leaf
            assert src.resolve().is_relative_to(DATA.resolve()) and dest.resolve().is_relative_to(DATA.resolve())
            src.rename(dest)
    for path in features:path.rename(data_archive/'features'/path.name)
    dump(ROOT/'plan.json',revised)
    dump(ROOT/'view_plan.json',[dict(r,episode_id=r['trajectory_id']+'_camera_a_blue',camera_id='camera_a',color='blue') for r in revised])
    dump(ROOT/'counts.json',dict(trajectories=len(revised),videos=len(revised),by_task={t:sum(r['task']==t for r in revised) for t in TASKS},seeds=SEEDS,plan_sha=sha(ROOT/'plan.json'),fixed_camera_and_color=True))
    dump(ARCHIVE/'repair_record.json',dict(reason='预定28像素检查失败；无正式模型成绩',before_max_screen_px=26.687758082579798,threshold_unchanged=28,changed=changed,archived_data=str(data_archive),other_1308_records_unchanged=True,old_smoke_features_archived=len(features),new_plan_sha=sha(ROOT/'plan.json')))
    print('archived failed group, updated only 4 directions; regenerate acceleration and repeat smoke/full audits')

if __name__=='__main__':main()
