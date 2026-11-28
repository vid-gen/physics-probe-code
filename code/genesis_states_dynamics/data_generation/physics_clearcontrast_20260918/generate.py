"""Genesis continuous integration + rendering into an independent data root; records states, masks, contacts and visibility."""
import os
os.environ.setdefault('PYOPENGL_PLATFORM','egl')
import argparse,gc
import numpy as np
import imageio.v2 as imageio
from common import *

def camera(r):
    mode=r['mode']
    if mode=='falling':return dict(pos=(0.,-10.3,3.65),lookat=(0.,0.,3.45),fov=43)
    if mode=='rotation':return dict(pos=(0.,-3.,5.),lookat=(0.,0.,.75),fov=35)
    if mode=='direction':return dict(pos=(0.,-6.,7.8),lookat=(0.,0.,.25),fov=51)
    if mode in ['kinematics','acceleration']:return dict(pos=(5.6,-9.,6.),lookat=(0.,0.,2.4),fov=45)
    return dict(pos=(0.,-7.8,3.1),lookat=(0.,0.,.25),fov=46)

def build(gs,r):
    scene=gs.Scene(sim_options=gs.options.SimOptions(dt=DT,gravity=(0.,0.,-r['gravity'])),
        rigid_options=gs.options.RigidOptions(enable_collision=True,friction_cone=gs.friction_cone.elliptic),
        vis_options=gs.options.VisOptions(segmentation_level='entity',background_color=(.88,.90,.94),
                                         show_world_frame=False,show_cameras=False),
        renderer=gs.renderers.Rasterizer(),show_viewer=False)
    scene.add_entity(gs.morphs.Plane(),material=gs.materials.Rigid(friction=r['mu']),
        surface=gs.surfaces.Rough(color=(.69,.71,.74,1.)))
    pos=(r['start_x'],r['start_y'],r['start_z'])
    morph=gs.morphs.Sphere(radius=.22,pos=pos) if r['mode']=='falling' else gs.morphs.Box(
        size=(1.5,.30,.20) if r['mode']=='rotation' else (.45,.45,.45),pos=pos)
    target=scene.add_entity(morph,material=gs.materials.Rigid(rho=1000.,friction=r['mu'],
        gravity_compensation=0. if r['mode'] in ['sliding','falling'] else 1.),
        surface=gs.surfaces.Rough(color=(.12,.38,.87,1.)))
    wall=None
    if r['wall_x'] is not None:
        wall=scene.add_entity(gs.morphs.Box(size=(.12,1.4,.8),pos=(r['wall_x'],0.,.4),fixed=True),
            material=gs.materials.Rigid(friction=.2),surface=gs.surfaces.Rough(color=(.24,.25,.28,1.)))
    cam=scene.add_camera(res=(RES,RES),GUI=False,**camera(r))
    scene.build();target.set_mass(r['mass']);target.set_dofs_damping([0.,0.,0.,0.,0.,r['damping']])
    if r['mode']=='sliding':
        for _ in range(32):scene.step()
    theta=np.deg2rad(r['direction'])
    velocity=r['velocity_override'] if r['velocity_override'] is not None else [r['speed']*np.cos(theta),r['speed']*np.sin(theta),r['vz']]
    target.set_dofs_velocity(list(velocity)+[0.,0.,r['omega']])
    segid=[int(k) for k,v in scene.segmentation_idx_dict.items() if v==int(target.idx)][0]
    return scene,cam,target,wall,segid

def generate_one(gs,r):
    from genesis.utils.misc import tensor_to_array as arr
    tid=r['trajectory_id'];base=DATA/'physics'/tid;out=DATA/'episodes'/(tid+'_camera_a_blue')
    if (out/'complete.json').exists():return
    base.mkdir(parents=True,exist_ok=True);out.mkdir(parents=True,exist_ok=True)
    scene,cam,target,wall,segid=build(gs,r)
    rgb=[];mask=[];pos=[];vel=[];quat=[];omega=[];contacts=[];forces=[]
    count=round(r['seconds']*FPS)+1;first_contact=None
    try:
        for f in range(count):
            rendered=cam.render(rgb=True,depth=False,segmentation=True,colorize_seg=False,normal=False)
            rgb.append(arr(rendered[0]).astype(np.uint8).copy());mask.append((arr(rendered[2])==segid).astype(np.uint8))
            pos.append(arr(target.get_pos()).copy());vel.append(arr(target.get_vel()).copy())
            quat.append(arr(target.get_quat()).copy());omega.append(arr(target.get_ang()).copy())
            contacts.append(wall is not None and len(arr(target.get_contacts(with_entity=wall)['position']))>0)
            active=r['pulse_start_step']<=f*8<r['pulse_start_step']+r['pulse_steps']
            forces.append(np.array(r['force_direction'])*r['force']*active)
            if f==count-1:break
            for sub in range(8):
                step=f*8+sub;active=r['pulse_start_step']<=step<r['pulse_start_step']+r['pulse_steps']
                force=np.array(r['force_direction'])*r['force']*active
                target.control_dofs_force(force.tolist()+[0.,0.,0.]);scene.step()
                if wall is not None and first_contact is None and len(arr(target.get_contacts(with_entity=wall)['position']))>0:
                    first_contact=(step+1)*DT
        p=np.array(pos);v=np.array(vel);q=np.array(quat);w=np.array(omega)
        state=dict(position=p,velocity=v,quaternion=q,angular_velocity=w,time=np.arange(count)/FPS,
                   wall_contact=np.array(contacts),force_frame_start=np.array(forces))
        np.savez_compressed(base/'states.npz',**state)
        digest=hashlib.sha256(np.round(np.c_[p,v,q,w],6).tobytes()).hexdigest()
        normalized=hashlib.sha256(np.round(np.c_[p-p[0],v,q,w],4).tobytes()).hexdigest()
        dump(base/'complete.json',dict(r,trajectory_sha=digest,normalized_trajectory_sha=normalized,
            state_sha=sha(base/'states.npz'),first_contact_time=first_contact,measured_mass=float(target.get_mass()),frames=count))
        rgb=np.stack(rgb);mask=np.stack(mask);margin=[];centres=[]
        for m in mask:
            yy,xx=np.nonzero(m)
            margin.append(int(min(xx.min(),RES-1-xx.max(),yy.min(),RES-1-yy.max())) if len(xx) else -1)
            centres.append([float(xx.mean()),float(yy.mean())] if len(xx) else [-1.,-1.])
        np.savez_compressed(out/'video.npz',rgb=rgb,target_mask=mask)
        imageio.mimwrite(out/'raw.mp4',rgb,fps=FPS,codec='libx264',quality=7,ffmpeg_params=['-threads','1'])
        dump(out/'complete.json',dict(episode_id=out.name,trajectory_id=tid,group=r['group'],camera='camera_a',color='blue',
            trajectory_sha=digest,normalized_trajectory_sha=normalized,state_sha=sha(base/'states.npz'),video_sha=sha(out/'video.npz'),
            first_rgb_sha=hashlib.sha256(rgb[0].tobytes()).hexdigest(),min_mask_pixels=int(mask.sum((1,2)).min()),
            min_border_margin=min(margin),screen_centres=centres,camera_config=camera(r)))
    finally:scene.destroy();gc.collect()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--tasks',nargs='*');ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
    rows=json.loads((ROOT/'plan.json').read_text())
    if args.tasks:rows=[r for r in rows if r['task'] in args.tasks]
    if args.smoke:rows=[r for r in rows if r['group'].endswith('g000')]
    import genesis as gs
    gs.init(backend=gs.gpu,precision='32',logging_level='warning',seed=2026091842)
    started=time.time()
    for i,r in enumerate(rows):
        if deadline_reached():status('deadline_checkpoint',done=i,total=len(rows));return
        generate_one(gs,r)
        if i%4==0 or i==len(rows)-1:
            status('generating',done=i+1,total=len(rows),task=r['task'])
            print(json.dumps(dict(physics=i+1,total=len(rows),task=r['task'],elapsed_s=time.time()-started)),flush=True)
    status('generation_done_pending_audit')
if __name__=='__main__':main()
