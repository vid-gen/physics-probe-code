"""CPU metal scan review: geometric face masks and RGB luminance, no renderer imports."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont


def face_masks(mask, config, position, quat):
    h,w=mask.shape
    cam=np.array(config['pos']); forward=np.array(config['lookat'])-cam;forward/=np.linalg.norm(forward)
    right=np.cross(forward,[0.,0.,1.]);right/=np.linalg.norm(right);up=np.cross(right,forward)
    yy,xx=np.indices((h,w));scale=np.tan(np.deg2rad(config['fov']/2))
    rays=forward+(2*(xx[...,None]+.5)/w-1)*scale*right+(1-2*(yy[...,None]+.5)/h)*scale*up
    qw,qx,qy,qz=quat
    rot=np.array([[1-2*(qy*qy+qz*qz),2*(qx*qy-qz*qw),2*(qx*qz+qy*qw)], [2*(qx*qy+qz*qw),1-2*(qx*qx+qz*qz),2*(qy*qz-qx*qw)], [2*(qx*qz-qy*qw),2*(qy*qz+qx*qw),1-2*(qx*qx+qy*qy)]])
    origin=(cam-position)@rot; rays=rays@rot
    with np.errstate(divide='ignore',invalid='ignore'):
        t0=(-.225-origin)/rays;t1=(.225-origin)/rays
    near=np.minimum(t0,t1);far=np.maximum(t0,t1)
    axis=near.argmax(-1);valid=(near.max(-1)<=far.min(-1)) & (mask!=0)
    results={}
    for name,ax in [('top',2),('front',1),('side',0)]:
        hit=valid & (axis==ax); interior=hit.copy()
        interior[1:] &= hit[:-1];interior[:-1] &=hit[1:];interior[:,1:] &=hit[:,:-1];interior[:,:-1] &=hit[:,1:]
        results[name]=interior
    return results


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--plan',required=True);ap.add_argument('--data',required=True);ap.add_argument('--out',required=True);args=ap.parse_args()
    rows=json.loads(Path(args.plan).read_text());out=Path(args.out);(out/'sheets').mkdir(parents=True,exist_ok=True)
    variants=list(dict.fromkeys((r['material'],r['candidate_id']) for r in rows));cw,ch=390,380
    im=Image.new('RGB',(4*cw,55+ch*len(variants)), '#eeeeee');draw=ImageDraw.Draw(im)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
    draw.text((10,10),'Metal scan | frame 16, crop 160 x 2 | unchanged lighting',font=font,fill='black');records=[]
    for r in rows:
        cam=r['cameras'][0];ep=Path(args.data)/cam['set']/cam['episode_id']
        with np.load(ep/'video.npz') as v:rgb=v['rgb'][16];mask=v['target_mask'][16]
        with np.load(ep/'states.npz') as s:faces=face_masks(mask,cam['config'],s['position'][16],s['quaternion'][16])
        luminance=rgb.astype(float)@np.array([.2126,.7152,.0722]);rec=dict(material=r['material'],candidate_id=r['candidate_id'],color_family=r['color_family'],color_rgb=r['color_rgb'],surface=r['surface'],texture_pattern=r['texture_pattern'])
        rec.update(mask_pixels=int(mask.sum()),luminance_mean=float(luminance[mask!=0].mean()),luminance_p95=float(np.percentile(luminance[mask!=0],95)))
        for face,hit in faces.items():rec[face+'_pixels']=int(hit.sum());rec[face+'_mean']=float(luminance[hit].mean()) if hit.any() else None
        rec['top_front_ratio']=rec['top_mean']/rec['front_mean'];records.append(rec)
        y=variants.index((r['material'],r['candidate_id']));x=int(r['color_family'][1:]);left=x*cw;top=55+y*ch
        yy,xx=np.nonzero(mask);cx=(xx.min()+xx.max())//2;cy=(yy.min()+yy.max())//2
        crop=Image.fromarray(rgb).crop((cx-80,cy-80,cx+80,cy+80)).resize((320,320),Image.Resampling.LANCZOS);im.paste(crop,(left,top))
        label=f"{r['material']} {r['candidate_id']} {r['color_family']} m={r['surface']['metallic']} r={r['surface']['roughness']}\nRGB {r['color_rgb']}\ntop/front {rec['top_mean']:.1f}/{rec['front_mean']:.1f}, p95 {rec['luminance_p95']:.1f}"
        draw.multiline_text((left+5,top+320),label,font=font,fill='black')
    for rec in records:
        if rec['material']=='metal':
            rec['comparisons']={}
            for mat in ['plastic','rubber']:
                ref=next(v for v in records if v['material']==mat and v['color_family']==rec['color_family'])
                rec['comparisons'][mat]={k:rec[k]-ref[k] for k in ['top_mean','front_mean','luminance_p95','top_front_ratio']}
    (out/'metal_v2_stats.json').write_text(json.dumps(dict(frame=16,luminance_definition='Rec.709 weights applied to stored RGB uint8, range 0..255, not linear radiance',face_definition='Ray-box intersection in actual pose; top local +Z and front local -Y, one-pixel erosion inside target mask',records=records),indent=2)+'\n')
    im.save(out/'sheets/metal_v2.png');print(out/'sheets/metal_v2.png')
if __name__=='__main__':main()
