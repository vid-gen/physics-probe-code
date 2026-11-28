"""Derive a PCA-reduced v2_fair mass store (label-free, transductive: PCA fit on all valid rows' features).
usage: python pca_store.py <src model dir/key> <new model name> <new key> <n_components>
e.g.   python pca_store.py T/features/mass136/pixel_img32/G32 pixel_img32_pca256 G32p256 256
Both reps (target_mask, mean) are projected with the PCA fit on target_mask. Writes T/features/mass136/<new>/<newkey>/."""
import json, shutil, sys, time
from pathlib import Path
import numpy as np
import torch

src, new, nkey, k = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
dst = src.parent.parent / new / nkey
if (dst / "DONE").exists():
    print("exists", dst); sys.exit(0)
z = np.load(src / "features.npz", allow_pickle=False)
X = torch.as_tensor(z["target_mask"], dtype=torch.float64)
mu = X.mean(0, keepdim=True)
U, S, Vh = torch.linalg.svd(X - mu, full_matrices=False)
W = Vh[:k].T
ev = (S[:k] ** 2).sum() / (S ** 2).sum()
out = {kk: z[kk] for kk in z.files}
for rep in ("target_mask", "mean"):
    out[rep] = ((torch.as_tensor(z[rep], dtype=torch.float64) - mu) @ W).to(torch.float32).numpy()
dst.mkdir(parents=True, exist_ok=True)
np.savez(dst / "features.npz", **out)
shutil.copy2(src / "index.parquet", dst / "index.parquet")
m = json.loads((src / "meta.json").read_text())
m["candidate_keys"] = [nkey]; m["candidate_positions"] = [nkey]; m["position"] = nkey; m["key"] = nkey; m["model"] = new
m["spec"] = dict(m["spec"]); m["spec"]["name"] = new; m["spec"]["positions"] = [nkey]
m["derived"] = {"from": str(src), "pca_components": k, "explained_var_ratio": float(ev),
                "fit": "torch fp64 SVD on all rows of target_mask (label-free, transductive)", "at": time.strftime("%F %T")}
(dst / "meta.json").write_text(json.dumps(m, indent=1, default=str))
(dst / "DONE").write_text(time.strftime("%F %T"))
print("wrote", dst, "explained", float(ev))
