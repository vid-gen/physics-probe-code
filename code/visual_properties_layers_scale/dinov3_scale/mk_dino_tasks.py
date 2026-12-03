"""Queue tasks for the DINOv3 size series on ABO mass.  usage: python mk_dino_tasks.py [--dry]"""
import os
import subprocess, sys
from pathlib import Path
T4 = Path(os.path.join(os.environ.get("OUTPUT_ROOT", ""), "temporal_and_shape_controls"))
B = Path(os.environ.get("VPLS_CODE", "")) / "dinov3_scale/bin"
RES = T4 / "R/res/abo_mass"
NL = {"dinov3_vits16": 12, "dinov3_vitb16": 12, "dinov3_vith16plus": 32, "dinov3_vit7b16": 40}
EXT = {"dinov3_vits16": (4, 8), "dinov3_vitb16": (5, 8), "dinov3_vith16plus": (12, 10), "dinov3_vit7b16": (34, 10),
       "dinov3_vitl16": (8, 8)}
DRY = "--dry" in sys.argv
keys_lines = []


def q(name, gpu, host, extra, cmd):
    if DRY:
        print(name, gpu, host, extra.replace("\n", " | "), cmd[:120]); return
    subprocess.run(["bash", str(Path(os.environ.get("VPLS_CODE", "")) / "dinov3_scale/queue/mktask.sh"), "R", name, str(gpu), str(host), extra, cmd], check=True)


def chunks(lst, n):
    return [lst[i:i + n] for i in range(0, len(lst), n)]


for m, L in NL.items():
    keys = [f"L{l:02d}" for l in range(1, L + 1)]
    keys_lines.append(f"{m} {','.join(keys)} -")
    p = f"1_DSCALE_{m}_R"
    g, h = EXT[m]
    q(f"{p}-ext", g, h, "", f"bash {B}/lw_extract.sh {m} mass136")
    q(f"{p}-ridge", 4, 24, f"# AFTER_TASK={p}-ext", f"bash {B}/lw_readout.sh mass {m}")
    q(f"{p}-anchor", 0, 2, f"# AFTER_TASK={p}-ridge",
      f"source ~/miniforge3/etc/profile.d/conda.sh && conda activate diffusion_encoder && python {B}/anchor_check.py {m}")
    big = m == "dinov3_vit7b16"
    groups = chunks(keys, 5 if big else 8)
    gnames = []
    for i, ks in enumerate(groups):
        n = f"{p}-mlpid-g{i}"
        gnames.append(n)
        q(n, 4 if big else 3, 8, f"# AFTER_TASK={p}-anchor\n# DEPENDS={RES}/{m}/ANCHOR_OK",
          f"bash {B}/mass_mlp.sh {m} {','.join(ks)} --folds in_domain")
    q(f"{p}-loco-best", 11 if big else 9, 12, f"# AFTER_TASK={','.join(gnames)}", f"bash {B}/mass_loco_best.sh {m}")
    q(f"{p}-heads", 0, 8, f"# AFTER_TASK={p}-loco-best,{p}-ridge,{','.join(gnames)}",
      f"source ~/miniforge3/etc/profile.d/conda.sh && conda activate diffusion_encoder && cd {T4}/R/wd && python {B}/heads_check.py mass {m}")
    q(f"9_CLEAN_mass136_{m}_R", 0, 1, f"# AFTER_TASK={p}-heads\n# DEPENDS={RES}/{m}/HEADS_OK",
      f"bash {os.environ.get('VPLS_CODE', '')}/dinov3_scale/queue/clean_features.sh mass136/{m} {RES}/{m}/HEADS_OK")

m = "dinov3_vitl16"; p = f"1_DSCALE_{m}_R"
q(f"{p}-ext", 8, 8, "", f"bash {B}/lw_extract.sh {m} mass136")
q(f"{p}-ridge", 4, 24, f"# AFTER_TASK={p}-ext", f"bash {B}/lw_readout.sh mass {m}")
q(f"{p}-mlpid-L21", 3, 8, f"# AFTER_TASK={p}-ext", f"bash {B}/mass_mlp.sh {m} L21 --folds in_domain")
q(f"{p}-anchor", 0, 2, f"# AFTER_TASK={p}-ridge,{p}-mlpid-L21",
  f"source ~/miniforge3/etc/profile.d/conda.sh && conda activate diffusion_encoder && python {B}/anchor_check.py {m}")
q(f"9_CLEAN_mass136_{m}_R", 0, 1, f"# AFTER_TASK={p}-anchor\n# DEPENDS={RES}/{m}/anchor.json",
  f"bash {os.environ.get('VPLS_CODE', '')}/dinov3_scale/queue/clean_features.sh mass136/{m} {RES}/{m}/anchor.json")
if not DRY:
    (Path(os.environ.get("VPLS_CODE", "")) / "dinov3_scale/keys.txt").write_text("\n".join(keys_lines) + "\n")
