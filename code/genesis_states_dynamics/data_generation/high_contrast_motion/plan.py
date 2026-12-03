"""Fix physical groups and partitions first, then generate the four-level videos; difficulty is never tuned on model test scores."""
import itertools
import numpy as np
from common import *

def make_plan():
    rows=[]; rng=np.random.default_rng(20260918041)
    def add(task,g,b,**kw):
        r=dict(task=task,group=f'clear18_{task}_g{g:03}',branch=b,
            trajectory_id=f'clear18_{task}_g{g:03}_b{b}',mass=1.,force=0.,mu=.01,gravity=9.81,
            speed=0.,direction=0.,omega=0.,damping=0.,vz=0.,velocity_override=None,
            force_direction=[1.,0.,0.],pulse_start_step=64,pulse_steps=128,
            seconds=2.,prefix_frames=33,start_x=-2.45,start_y=0.,start_z=.25,
            mode='horizontal',wall_x=None,cameras=['camera_a'],colors=['blue'],concept=0.)
        r.update(kw);rows.append(r)
    for task,values,durations in [('mass',[.5,.75,1.,1.5],range(113,142,4)),
                                 ('force',[2.5,4.,5.5,7.5],range(81,110,4))]:
        for g,(dur,onset) in enumerate(itertools.product(durations,[45,57,69,81])):
            x=float(rng.uniform(-2.50,-2.40));y=float(rng.uniform(-.18,.18))
            for b,value in enumerate(values):
                add(task,g,b,mass=value if task=='mass' else 1.,force=3. if task=='mass' else value,
                    pulse_steps=dur,pulse_start_step=onset,start_x=x,start_y=y,concept=value)
    for g,(v,theta) in enumerate(itertools.product(np.linspace(3.21,3.49,8),[-5.,-1.5,2.5,6.5])):
        for b,mu in enumerate([.12,.20,.30,.40]):
            add('friction',g,b,mode='sliding',mu=mu,speed=float(v),direction=theta,
                start_z=.225,prefix_frames=33,concept=mu)
    for g,(vx,vz) in enumerate(itertools.product(np.linspace(.13,.69,8),[-.12,.04,.20,.36])):
        for b,value in enumerate([4.,6.,9.,12.]):
            add('gravity',g,b,mode='falling',gravity=value,speed=float(vx),vz=vz,
                start_x=-.35,start_y=0.,start_z=6.65,seconds=1.,prefix_frames=17,concept=value)
    for g,omega in enumerate(np.linspace(4.91,7.31,48)):
        for b,damp in enumerate([.025,.09,.18,.34]):
            add('rotation',g,b,mode='rotation',omega=float(omega)*(1 if g%2==0 else -1),damping=damp,
                start_x=0.,start_y=0.,start_z=.75,prefix_frames=33,concept=damp)
    for g,(v,mu) in enumerate(itertools.product(np.linspace(3.09,3.54,10),np.linspace(.083,.127,8))):
        contact_t=1.55+.10*(g%8)/7
        gap=float(v*contact_t-.5*mu*9.81*contact_t**2)
        for b,friction in enumerate([float(mu),float(mu*4.)]):
            add('contact',g,b,mode='sliding',speed=float(v),mu=friction,start_z=.225,
                wall_x=-2.45+.225+.06+gap,seconds=2.25,prefix_frames=33,concept=friction)
    starts=[(-1.30,-.75,1.35),(1.25,.70,3.45),(-1.15,.70,3.30),(1.20,-.65,1.50)]
    for g in range(48):
        vel=rng.uniform([-.60,-.42,-.36],[.60,.42,.36]).tolist()
        if np.linalg.norm(vel)<.22:vel[0]=.32 if g%2 else -.32
        for b,(x,y,z) in enumerate(starts):
            add('kinematics',g,b,mode='kinematics',velocity_override=vel,
                start_x=x,start_y=y,start_z=z,prefix_frames=33,concept=float(np.linalg.norm(vel)))
    for g in range(32):
        zz=1-2*(g+.5)/32;phi=g*np.pi*(3-np.sqrt(5));rr=np.sqrt(1-zz*zz)
        unit=np.array([rr*np.cos(phi),rr*np.sin(phi),zz])
        ray=np.array([-5.6,9.,2.8-6.]);ray=ray/np.linalg.norm(ray)
        for _ in range(4):
            if abs(np.dot(unit,ray))<=.90:break
            unit=np.array([-unit[1],unit[0],unit[2]])
        assert abs(np.dot(unit,ray))<=.90
        if g == 19:
            unit=np.array([-unit[1],unit[0],unit[2]])
        vel=rng.uniform(-.12,.12,3).tolist()
        for b,acc in enumerate([.6,1.2,1.8,2.4]):
            add('acceleration',g,b,mode='acceleration',force=acc,mass=1.,force_direction=unit.tolist(),
                velocity_override=vel,pulse_start_step=32+g%4*3,pulse_steps=192+g//4*2,
                start_x=0.,start_y=0.,start_z=2.8,seconds=1.75,prefix_frames=33,concept=acc)
    for g,angle in enumerate(3.75+np.arange(32)*11.25):
        for b,speed in enumerate([.73,1.02,1.31,1.60]):
            add('direction',g,b,mode='direction',speed=speed,direction=float(angle),
                start_x=0.,start_y=0.,start_z=.25,seconds=2.,prefix_frames=33,concept=float(angle))
    for seed in SEEDS:
        for task in TASKS:
            part=[r for r in rows if r['task']==task];groups=sorted({r['group'] for r in part})
            if task=='direction':
                fold=seed-SEEDS[0]
                mapping={g:['train','train','val','test'][(i+fold)%4] for i,g in enumerate(groups)}
            else:
                np.random.default_rng(seed).shuffle(groups);n=len(groups)
                mapping={g:'train' if i<n//2 else 'val' if i<3*n//4 else 'test' for i,g in enumerate(groups)}
            for r in part:r[f'split_{seed}']=mapping[r['group']]
    for r in rows:r['splits']={str(s):r[f'split_{s}'] for s in SEEDS}
    return rows

def main():
    DATA.mkdir(parents=True,exist_ok=True);rows=make_plan()
    for name,content in [('plan.json',rows),('view_plan.json',[dict(r,episode_id=r['trajectory_id']+'_camera_a_blue',camera_id='camera_a',color='blue') for r in rows])]:
        p=ROOT/name
        if p.exists():assert json.loads(p.read_text())==content,'已锁定计划禁止覆盖'
        else:dump(p,content)
    count={t:sum(r['task']==t for r in rows) for t in TASKS}
    dump(ROOT/'counts.json',dict(trajectories=len(rows),videos=len(rows),by_task=count,seeds=SEEDS,
        plan_sha=sha(ROOT/'plan.json'),fixed_camera_and_color=True))
    print(json.dumps(count),len(rows))
if __name__=='__main__':main()
