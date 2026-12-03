"""preview + audit of rendered new-shape episodes: frames 0/16/32/64 side by side -> PNG; tilt / omega / margin / mask stats."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image
data, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
for ep in sorted(data.glob('*/*/episode_complete.json')):
    d = ep.parent
    ph = json.loads((d / 'physics_complete.json').read_text()); ec = json.loads(ep.read_text())
    st = np.load(d / 'states.npz'); v = np.load(d / 'video.npz')
    rgb = v['rgb']; c = ph['prefix_frames']
    Image.fromarray(np.concatenate([rgb[i] for i in (0, 16, 32, 64)], 1)).save(out / f'{d.name}.png')
    p, vel = st['position'], st['velocity']
    print(json.dumps(dict(ep=d.name, max_tilt_deg=round(ph['max_tilt_deg'], 3), max_abs_omega=round(ph['max_abs_omega'], 4),
                          min_margin=ec['min_border_margin'], min_mask=ec['min_mask_pixels'], z0=round(float(p[0, 2]), 4), zc=round(float(p[c - 1, 2]), 4),
                          speed0=round(float(np.linalg.norm(vel[0])), 3), speed_c=round(float(np.linalg.norm(vel[c - 1])), 3),
                          vx_mean=round(float(vel[:c, 0].mean()), 4), vy_mean=round(float(vel[:c, 1].mean()), 4), mass=ph['measured_mass'])))
