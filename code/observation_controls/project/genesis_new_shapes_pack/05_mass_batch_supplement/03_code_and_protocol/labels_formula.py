"""labels(): verbatim copy of labels() from Genesis_P1-4去相关补充包_20261106/03_code_and_protocol/build_manifest.py (main-set labels.py formulas)."""
import numpy as np
FPS = 32

def labels(r, st):
    p, v, w, t, q = st['position'], st['velocity'], st['angular_velocity'], st['time'], st['quaternion']
    c = r['prefix_frames']
    meanv = v[:c].mean(0)
    delta = p[-1] - p[c - 1]
    acc = np.diff(v[:c], axis=0) * FPS
    if r['force'] > 0:
        valid = np.array([(f * 8 >= r['pulse_start_step'] and (f + 1) * 8 <= r['pulse_start_step'] + r['pulse_steps']) for f in range(c - 1)])
        a = acc[valid].mean(0)
    else:
        a = acc.mean(0)
    obs, fut = w[:c, 2], w[c - 1:, 2]
    yaw = np.unwrap(np.arctan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2)))
    out = dict(mass_log10=float(np.log10(r['mass'])), force=r['force'], friction=r['mu'], gravity=r['gravity'], damping=r['damping'],
               speed_mean=float(np.linalg.norm(v[:c], axis=1).mean()), speed_vector_mean=float(np.linalg.norm(meanv)),
               speed_horizontal=float(np.linalg.norm(v[:c, :2], axis=1).mean()), speed_vertical_abs=float(np.abs(v[:c, 2]).mean()),
               vx=float(meanv[0]), vy=float(meanv[1]), vz=float(meanv[2]),
               position_x=float(p[c - 1, 0]), position_y=float(p[c - 1, 1]), position_z=float(p[c - 1, 2]),
               acceleration_x=float(a[0]), acceleration_y=float(a[1]), acceleration_z=float(a[2]), acceleration_mag=float(np.linalg.norm(a)),
               omega_mean=float(np.linalg.norm(w[:c], axis=1).mean()), omega_signed_mean=float(obs.mean()),
               omega_terminal=float(w[c - 1, 2]), future_omega=float(w[-1, 2]),
               direction_cos=float(np.cos(np.deg2rad(r['direction']))), direction_sin=float(np.sin(np.deg2rad(r['direction']))),
               future_displacement=float(np.linalg.norm(delta)), future_displacement_x=float(delta[0]),
               future_displacement_y=float(delta[1]), future_displacement_z=float(delta[2]), future_drop=float(-delta[2]),
               future_angle=float(np.trapezoid(fut, t[c - 1:])), future_velocity_x=float(v[-1, 0]),
               future_velocity_y=float(v[-1, 1]), future_velocity_z=float(v[-1, 2]), future_contact=0,
               initial_speed=float(np.linalg.norm(v[0])), initial_omega=float(w[0, 2]), terminal_speed=float(np.linalg.norm(v[c - 1])),
               observation_seconds=float(t[c - 1]), future_seconds=float(t[-1] - t[c - 1]),
               mu=r['mu'], end_x=float(p[c - 1, 0]), end_y=float(p[c - 1, 1]), start_x0=float(p[0, 0]), start_y0=float(p[0, 1]),
               end_yaw=float(yaw[c - 1]), end_yaw_cos=float(np.cos(4 * yaw[c - 1])), end_yaw_sin=float(np.sin(4 * yaw[c - 1])))
    return out


