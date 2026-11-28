"""只重放已保存的真实Genesis状态，摄像机之外的变量不改变。"""
from camera_common import *
import argparse,gc
import imageio.v2 as imageio

def render_one(gs,row,save_examples=False):
    if all((ep_path(row,v)/'complete.json').exists() for v in VIEWS):return
    gen=load_module('cam23_source_generator',C.SOURCE/'generate.py')
    scene,cam,target,wall,segid=gen.build(gs,row)
    from genesis.utils.misc import tensor_to_array as arr
    source=states_path(row);
    with np.load(source) as data:p=data['position'].copy();q=data['quaternion'].copy();tt=data['time'].copy()
    with np.load(Path(row['episode_dir'])/'video.npz') as old:
        old_rgb=old['rgb'][:row['prefix_frames']].copy();old_mask=old['target_mask'][:row['prefix_frames']].copy()
    count=row['prefix_frames'];rgb={v:[] for v in VIEWS};masks={v:[] for v in VIEWS};checks=[]
    indices={0,count//2,count-1};cams=row['cameras_new'];pos_error=0.;quat_error=0.
    try:
        for frame in range(count):
            target.set_pos(p[frame],relative=True);target.set_quat(q[frame],relative=True)
            pos_error=max(pos_error,float(np.max(abs(arr(target.get_pos())-p[frame]))))
            now=arr(target.get_quat());quat_error=max(quat_error,float(min(np.max(abs(now-q[frame])),np.max(abs(now+q[frame])))))
            for view in (['original'] if frame in indices else [])+VIEWS:
                conf=cams[view];cam.set_pose(pos=conf['pos'],lookat=conf['lookat'],up=(0.,0.,1.))
                rend=cam.render(rgb=True,segmentation=True,colorize_seg=False,force_render=True)
                image=arr(rend[0]).astype('uint8').copy();mask=(arr(rend[2])==segid).astype('uint8')
                if view=='original':
                    union=np.logical_or(mask,old_mask[frame]).sum();intersection=np.logical_and(mask,old_mask[frame]).sum()
                    error=float(np.abs(image.astype(float)-old_rgb[frame].astype(float)).mean())
                    iou=float(intersection/max(union,1));checks.append(dict(frame=frame,rgb_mae=error,mask_iou=iou))
                    if not (error<=.5 and iou>=.995):
                        from PIL import Image
                        debug=ROOT/'results/replay_debug';debug.mkdir(parents=True,exist_ok=True)
                        Image.fromarray(np.concatenate([old_rgb[frame],image],axis=1)).save(debug/'old_new.png')
                        def center(m):
                            yy,xx=np.nonzero(m);return [float(xx.mean()),float(yy.mean())]
                        dump(debug/'failure.json',dict(episode=row['episode_id'],frame=frame,
                            original_center=center(old_mask[frame]),new_center=center(mask),
                            expected_pos=p[frame].tolist(),actual_pos=arr(target.get_pos()).tolist(),
                            expected_quat=q[frame].tolist(),actual_quat=arr(target.get_quat()).tolist(),checks=checks))
                        raise AssertionError((row['episode_id'],'replay mismatch',checks[-1]))
                else:rgb[view].append(image);masks[view].append(mask)
        assert pos_error<1e-5 and quat_error<1e-5
        for view in VIEWS:
            out=ep_path(row,view);out.mkdir(parents=True,exist_ok=True)
            xx=np.stack(rgb[view]);mm=np.stack(masks[view]);margins=[];pixels=[]
            for m in mm:
                y,x=np.nonzero(m);pixels.append(len(x))
                margins.append(int(min(x.min(),383-x.max(),y.min(),383-y.max())) if len(x) else -1)
            valid=min(pixels)>=35 and min(margins)>=3
            tmp=out/'video.tmp.npz';np.savez_compressed(tmp,rgb=xx,target_mask=mm);tmp.replace(out/'video.npz')
            if save_examples:imageio.mimwrite(out/'visible.mp4',xx,fps=32,codec='libx264',quality=7,ffmpeg_params=['-threads','1'])
            metadata=dict(episode_id=row['episode_id'],trajectory_id=row['trajectory_id'],group=row['group'],view=view,
                prefix_frames=count,source_state_sha=row['source_state_sha'],video_sha=sha(out/'video.npz'),
                camera=cams[view],min_mask_pixels=min(pixels),min_border_margin=min(margins),
                visibility_passed=valid,replay_checks=checks,replay_pos_max_error=pos_error,replay_quat_max_error=quat_error,
                time_start=float(tt[0]),time_end=float(tt[count-1]),no_simulation_step=True)
            dump(out/'complete.json',metadata)
            assert valid,(row['episode_id'],view,'visibility failed',min(pixels),min(margins))
    finally:scene.destroy();gc.collect()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    rows=records()
    if args.smoke:rows=[next(r for r in rows if r['task']==t) for t in R.TARGETS]
    import genesis as gs
    gs.init(backend=gs.gpu,precision='32',logging_level='warning',seed=2026091842)
    started=time.time();firsts={next(r['episode_id'] for r in records() if r['task']==t) for t in R.TARGETS}
    for i,row in enumerate(rows):
        render_one(gs,row,save_examples=row['episode_id'] in firsts)
        if i%8==0 or i==len(rows)-1:
            state('render',done=i+1,total=len(rows),task=row['task'],seconds=time.time()-started)
            print(json.dumps(read(ROOT/'job_state.json')),flush=True)
    report=dict(status='passed',smoke=args.smoke,trajectories=len(rows),new_videos=2*len(rows),seconds=time.time()-started)
    dump(ROOT/'results'/('render_smoke.json' if args.smoke else 'render_complete.json'),report)
    print(json.dumps(report),flush=True)
if __name__=='__main__':main()
