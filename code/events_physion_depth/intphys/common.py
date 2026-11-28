"""video-encoder IntPhys (IntPhys v3 refill for video encoders) shared constants. Never imports torch.
[release copy]"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

EI = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("DATA_ROOT", "."))
OUTPUT_ROOT = Path(os.environ.get("OUTPUT_ROOT", "./outputs"))
CODE = EI.parent
CO = EI
T04 = EI / "extractors/frame_extractor"
T09 = EI
SRC = EI / "lib"
SRC_V3 = SRC / "mass_probe/intphys/readout_v3"
MANIFEST_DIR = Path(os.environ.get("INTPHYS_MANIFEST_DIR", str(EI.parents[2] / "manifests/events_physion_depth/intphys")))
MANIFEST = MANIFEST_DIR / "intphys_manifest_v1.csv"
SPLITS = MANIFEST_DIR / "intphys_splits_v1.json"
FRAMES = ROOT / "intphys_frames"
FEAT_ROOT = Path(os.environ.get("EI_FEAT_ROOT", str(OUTPUT_ROOT / "features/intphys2")))
VROOT = OUTPUT_ROOT / "intphys_vroot"
RESULTS = VROOT / "diffusion_encoder/results/intphys_v3"
LOGS = OUTPUT_ROOT / "logs/intphys"
FROZEN_V3_ORIGINAL = "v3:02a5f6c2cd50632552927f4d241f188538c58e3f"
FROZEN_V3 = os.environ.get("INTPHYS_V3_EXPECTED_VERSION", "")
ENV_READOUT = "diffusion_encoder"
N_CLIPS = 1432

CKPTS = {
    "vjepa2_vitl_256": dict(L=24, D=1024, wgb=1.3,  pgb=0.6, env="vjepa_probe"),
    "vjepa2_vith_256": dict(L=32, D=1280, wgb=2.6,  pgb=1.3, env="vjepa_probe"),
    "vjepa2_vitg_256": dict(L=40, D=1408, wgb=4.1,  pgb=2.1, env="vjepa_probe"),
    "vjepa2_vitg_384": dict(L=40, D=1408, wgb=4.1,  pgb=2.1, env="vjepa_probe"),
    "vjepa21_vitb":    dict(L=12, D=768,  wgb=1.7,  pgb=0.2, env="vjepa_probe"),
    "vjepa21_vitl":    dict(L=24, D=1024, wgb=5.2,  pgb=0.6, env="vjepa_probe"),
    "vjepa21_vitg":    dict(L=40, D=1408, wgb=16.9, pgb=2.1, env="vjepa_probe"),
    "vjepa21_vitG":    dict(L=48, D=1664, wgb=30.2, pgb=4.0, env="vjepa_probe"),
    "videomaev2_b":    dict(L=12, D=768,  wgb=0.2,  pgb=0.2, env="vjepa_probe"),
    "videomaev2_g":    dict(L=40, D=1408, wgb=2.1,  pgb=2.0, env="vjepa_probe"),
    "videoprism_b":    dict(L=16, D=768,  wgb=0.5,  pgb=0.3, env="videoprism_jax"),
    "videoprism_l":    dict(L=28, D=1024, wgb=1.5,  pgb=0.7, env="videoprism_jax"),
    "qwen3vl_2b_vis":  dict(L=24, D=1024, wgb=0.8,  pgb=0.8, env="vjepa_probe"),
    "qwen3vl_4b_vis":  dict(L=24, D=1024, wgb=0.8,  pgb=0.8, env="vjepa_probe"),
    "qwen3vl_8b_vis":  dict(L=27, D=1152, wgb=1.2,  pgb=1.2, env="vjepa_probe"),
}
OLD_ROWS = ("vjepa2_vitg_384", "vjepa21_vitG")
TAIL = ("vjepa21_vitg",)


def feature_gb(L, D, n=N_CLIPS):
    """npz payload: global (L,1,32,D) + grid4 (L,1,32,16,D), fp16."""
    return n * L * D * 32 * 17 * 2 / 1e9


def readout_ram_gb(L, D):
    return int(math.ceil(1.65 * feature_gb(L, D) + 10))


def feat_dir(ckpt, root=None):
    return Path(root or FEAT_ROOT) / ckpt / "main"


def done_marker(ckpt, root=None):
    return Path(root or FEAT_ROOT) / ckpt / "EXTRACT_DONE.json"


def out_dir(ckpt):
    return RESULTS / ckpt


def cgroup_memory():
    """(limit_bytes, current_bytes) of the tightest cgroup-v2 ancestor with a finite memory.max."""
    best = None
    try:
        rel = [l.split(":", 2)[2] for l in open("/proc/self/cgroup").read().splitlines() if l.startswith("0::")][0]
    except Exception:
        return None
    p = Path("/sys/fs/cgroup" + rel.rstrip("/"))
    while True:
        try:
            mx = (p / "memory.max").read_text().strip()
            cur = int((p / "memory.current").read_text())
            if mx != "max":
                lim = int(mx)
                if best is None or lim - cur < best[0] - best[1]:
                    best = (lim, cur)
        except Exception:
            pass
        if p == Path("/sys/fs/cgroup") or str(p) == "/":
            break
        p = p.parent
    return best


def memory_headroom_gb():
    m = cgroup_memory()
    return None if m is None else (m[0] - m[1]) / 1e9


def manifest_rows():
    import csv
    with MANIFEST.open(newline="") as f:
        return list(csv.DictReader(f))


def expected_clips(rows=None):
    """Extraction set in readout order: in_train (main+dev) then IntPhys2 Debug."""
    rows = rows if rows is not None else manifest_rows()
    train = [r["clip_id"] for r in rows if r["in_train"].strip().lower() in ("true", "1")]
    debug = [r["clip_id"] for r in rows if r["subset"].casefold() == "debug"]
    return train + debug


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, sort_keys=True, default=str) + "\n")
    os.replace(tmp, path)
