"""(Original non-English docstring omitted in the public release.)"""
import argparse
import numpy as np
from common import *

def one(r):
    states=dict(np.load(DATA/'physics'/r['trajectory_id']/'states.npz'))
    meta=json.loads((DATA/'physics'/r['trajectory_id']/'complete.json').read_text())
    p=states['position'];v=states['velocity'];w=states['angular_velocity'];t=states['time'];c=r['prefix_frames']
    assert 2<c<len(t), '所有任务必须有真正未观察的后缀'
    meanv=v[:c].mean(0);delta=p[-1]-p[c-1]
    acceleration=np.diff(v[:c],axis=0)*FPS
    if r['force']>0:
        valid=np.array([(f*8>=r['pulse_start_step'] and (f+1)*8<=r['pulse_start_step']+r['pulse_steps']) for f in range(c-1)])
        assert valid.any();a=acceleration[valid].mean(0);acc_window=np.where(valid)[0].tolist()
    else:a=acceleration.mean(0);acc_window=list(range(c-1))
    observed=w[:c,2];future=w[c-1:,2]
    values=dict(mass_log10=float(np.log10(r['mass'])),force=r['force'],friction=r['mu'],gravity=r['gravity'],damping=r['damping'],
        speed_mean=float(np.linalg.norm(v[:c],axis=1).mean()),speed_vector_mean=float(np.linalg.norm(meanv)),
        speed_horizontal=float(np.linalg.norm(v[:c,:2],axis=1).mean()),speed_vertical_abs=float(np.abs(v[:c,2]).mean()),
        vx=float(meanv[0]),vy=float(meanv[1]),vz=float(meanv[2]),
        position_x=float(p[c-1,0]),position_y=float(p[c-1,1]),position_z=float(p[c-1,2]),
        acceleration_x=float(a[0]),acceleration_y=float(a[1]),acceleration_z=float(a[2]),acceleration_mag=float(np.linalg.norm(a)),
        omega_mean=float(np.linalg.norm(w[:c],axis=1).mean()),omega_signed_mean=float(observed.mean()),
        omega_terminal=float(w[c-1,2]),future_omega=float(w[-1,2]),
        direction_cos=float(np.cos(np.deg2rad(r['direction']))),direction_sin=float(np.sin(np.deg2rad(r['direction']))),
        future_displacement=float(np.linalg.norm(delta)),future_displacement_x=float(delta[0]),future_displacement_y=float(delta[1]),future_displacement_z=float(delta[2]),
        future_drop=float(-delta[2]),future_angle=float(np.trapezoid(future,t[c-1:])),
        future_velocity_x=float(v[-1,0]),future_velocity_y=float(v[-1,1]),future_velocity_z=float(v[-1,2]),
        future_contact=int(meta['first_contact_time'] is not None and t[c-1]<meta['first_contact_time']<=t[-1]),
        initial_speed=float(np.linalg.norm(v[0])),initial_omega=float(w[0,2]),terminal_speed=float(np.linalg.norm(v[c-1])),
        observation_seconds=float(t[c-1]),future_seconds=float(t[-1]-t[c-1]),acceleration_intervals=acc_window,
        source_state_sha=meta['state_sha'])
    return dict(r,**values)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
    rows=json.loads((ROOT/'view_plan.json').read_text())
    if args.smoke:rows=[r for r in rows if r['group'].endswith('g000')]
    data=[one(r) for r in rows];path=ROOT/('smoke_labels.json' if args.smoke else 'labels.json')
    dump(path,data);print('labels',len(data))
if __name__=='__main__':main()
