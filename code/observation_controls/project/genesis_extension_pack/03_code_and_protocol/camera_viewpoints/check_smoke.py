"""只核对回放和可见性并生成检查图，不接触新机位模型成绩。"""
from camera_common import *
from PIL import Image,ImageDraw,ImageFont

def main():
    rows=[next(r for r in records() if r['task']==t) for t in R.TARGETS]
    checks=[];font=ImageFont.truetype(os.environ.get('CJK_FONT', 'msyh.ttc'),20)
    panel=Image.new('RGB',(384*3,424*len(rows)),(255,255,255));draw=ImageDraw.Draw(panel)
    names={'mass':'质量','force':'外力','friction':'摩擦','gravity':'重力','rotation':'旋转','contact':'接触',
        'kinematics':'三维运动','direction':'方向','acceleration':'加速度'}
    for i,row in enumerate(rows):
        frame=row['prefix_frames']-1
        with np.load(main_episode(row)/'video.npz') as d:old=d['rgb'][frame]
        ims=[old]
        for view in VIEWS:
            meta=read(ep_path(row,view)/'complete.json');assert meta['visibility_passed']
            assert all(c['rgb_mae']<=.5 and c['mask_iou']>=.995 for c in meta['replay_checks'])
            with np.load(ep_path(row,view)/'video.npz') as d:ims.append(d['rgb'][frame])
            checks.append(dict(task=row['task'],view=view,checks=meta['replay_checks'],pixels=meta['min_mask_pixels'],margin=meta['min_border_margin']))
        for j,(img,title) in enumerate(zip(ims,['原机位','水平角度 +35°','俯视角度 +15°'])):
            draw.text((j*384+6,i*424+6),names[row['task']]+'｜'+title,fill='black',font=font)
            panel.paste(Image.fromarray(img),(j*384,i*424+36))
    panel.save(ROOT/'viewpoint_task_checks.png')
    dump(ROOT/'results/smoke_audit.json',dict(status='passed',checks=checks))
    print(json.dumps(dict(status='passed',checks=len(checks),max_replay_rgb_mae=max(c['rgb_mae'] for r in checks for c in r['checks']),
        min_replay_mask_iou=min(c['mask_iou'] for r in checks for c in r['checks']))),flush=True)

if __name__=='__main__':main()
