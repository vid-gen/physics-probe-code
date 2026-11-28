"""Check: batched v2_fair venc adapter == venc per-image forward_layers (image protocol, mean over slices)."""
import os
import sys, json, numpy as np, torch
sys.path.insert(0, os.path.join(os.environ.get("VPLS_CODE", ""), "single_image_video_encoders/v2f_models"))
import venc_v2f as V
from PIL import Image
import glob
name = sys.argv[1]
spec = V.SPECS[name]
ex = V.build(spec, "cuda:0")
S = spec.input_side
files = sorted(glob.glob(os.path.join(os.environ.get("DATA_ROOT", ""), "data/ABO_derived/mass136_dataset/**/*.jpg"), recursive=True))[:3]
u8 = np.stack([np.asarray(Image.open(f).convert("RGB").resize((S, S))) for f in files])
x01 = torch.from_numpy(u8).permute(0, 3, 1, 2).float().div(255).cuda()
out = ex.extract(x01)
res = {}
for j, l in enumerate(ex.layers):
    diffs = []
    for i in range(len(files)):
        ref = ex.enc.forward_layers(u8[i:i+1], layers=[l - 1], input_res=S)[0].float().mean(0)
        a = out[f"L{l:02d}" if False else V.layer_key(l)][i]
        diffs.append(float((a - ref).abs().max() / ref.abs().max()))
    res[V.layer_key(l)] = max(diffs)
print(json.dumps({"model": name, "n_img": len(files), "max_rel_absdiff_per_layer": res}))
