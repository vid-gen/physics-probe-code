"""Smoke check of the fallback switch on the --limit 160 PACO stores (ltx/smoke/{nofb,fb,lwfb})."""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(os.environ["DATA_ROOT"]); RUN = Path(os.environ["OUTPUT_ROOT"])
sys.path.insert(0, str(Path(os.environ["PROBE_REPO"]) / "src")); sys.path.insert(0, str(Path(os.environ["SUPP_CODE"]) / "ltx"))
SM = RUN / "ltx/smoke"
def load(name, key):
    d = SM / name / "paco_material/ltx25_22b" / key
    z = np.load(d / "features.npz"); return {k: z[k] for k in z.files}, pd.read_parquet(d / "index.parquet"), json.loads((d / "meta.json").read_text())
out = {}
for key in ("L29_s0.000", "L29_s0.150", "L29_s0.255", "L29_s0.420"):
    a, ia, _ = load("nofb", key); b, ib, mb = load("fb", key)
    assert (ia.sample_id.values == ib.sample_id.values).all()
    nh = a["n_hard"]; hard = nh >= 1
    r = {"n_rows": int(nh.size), "n_hard_ge1": int(hard.sum()), "n_zero_hard": int((~hard).sum()),
         "stats_identical": bool(all(np.array_equal(a[s], b[s]) for s in ("valid", "n_hard", "occ_sum"))),
         "fb_meta_flag": mb["spec"]["extra"].get("material_zero_hard_fallback")}
    for rep in [k for k in a if k not in ("valid", "n_hard", "occ_sum", "sample_id")]:
        r[f"{rep}_maxdiff_hard_rows"] = float(np.abs(a[rep][hard] - b[rep][hard]).max())
        r[f"{rep}_maxdiff_zero_hard_rows"] = float(np.abs(a[rep][~hard] - b[rep][~hard]).max()) if (~hard).any() else None
    out[key] = r
b, ib, _ = load("fb", "L29_s0.420"); c, ic, mc = load("lwfb", "L29_s0.420")
out["fb_vs_lwfb_L29_s0.420_maxdiff"] = {rep: float(np.abs(b[rep].astype(np.float64) - c[rep].astype(np.float64)).max()) for rep in b if rep in c and rep != "sample_id"}
out["lwfb_keys"] = sorted(p.name for p in (SM / "lwfb/paco_material/ltx25_22b").iterdir() if p.is_dir())
from mass_probe.v2_fair import common as C
import ltxfb_v2f
tb = C.load_task_table("paco_material", limit=160)
orig = C.material_object_weights
ltxfb_v2f.install_maxcover_patch(); new = C.material_object_weights
nbad = nties = nfb = 0
from PIL import Image
for g in tb.groups:
    hw = Image.open(tb.df.loc[g[0], "rgb_abspath"]).size[::-1]
    for r in g:
        try:
            m = C.letterbox_mask(C.read_mask_binary(tb.df.loc[r, "mask_abspath"], expect_hw=hw), 512)[None]
        except Exception:
            continue
        w0, n0, o0 = orig(m, (16, 16)); w1, n1, o1 = new(m, (16, 16))
        occ = C.patch_occupancy(m.float(), (16, 16)).flatten(1)[0].numpy()
        if n0.item() >= 1:
            nbad += int(not torch.equal(w0, w1))
        else:
            nfb += 1
            ref = ((occ == occ.max()) & (occ > 0)).astype(np.float32)
            nbad += int(not np.array_equal(ref, w1[0].numpy())); nties += int(ref.sum() > 1)
        nbad += int(not (torch.equal(n0, n1) and torch.equal(o0, o1)))
out["weights_check"] = {"n_mismatch": nbad, "n_fallback_rows": nfb, "n_fallback_with_ties": nties}
os.environ["LTX_ZERO_HARD_FALLBACK"] = "max_cover"
import fbpatch; fbpatch.install()
from mass_probe.v2_fair.readout import stores as ST
canon = pd.read_parquet(Path(os.environ.get("CANON_ROOT", os.path.join(os.environ["DATA_ROOT"], "canon"))) / "features/material_pair/paco/vitl16/index.parquet")
st = ST.MaterialStore.open("ltx25_22b", "paco", SM / "fb/paco_material/ltx25_22b", canon, allow_partial=True)
out["fbpatch"] = st.meta.get("zero_hard_fallback"); out["fbpatch_valid_covered"] = int((st.valid & st.covered).sum()); out["covered"] = int(st.covered.sum())
try:
    ST.MaterialStore.open("ltx25_22b", "paco", SM / "nofb/paco_material/ltx25_22b", canon, allow_partial=True)
    out["fbpatch_refuses_nofb_store"] = False
except SystemExit as e:
    out["fbpatch_refuses_nofb_store"] = str(e)[:120]
(SM / "smoke_check.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
