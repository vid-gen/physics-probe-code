#!/usr/bin/env python3
"""Verify a checkpoint's IntPhys feature directory and publish EXTRACT_DONE.json (gate for the readout task).

Checks every expected clip (1432 = 1372 in_train + 60 Debug): npz present, same protocol_hash, array headers
(dtype fp16, shapes (L,1,32,D) / (L,1,32,16,D)) read from the zip without loading data. Finiteness was already
validated before each save (frame-extractor validate_features) and is re-validated by the v3 resident loader.
--full additionally loads every array and checks finiteness.
exit 0 = complete (marker written), 2 = incomplete/inconsistent.
"""
import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C


def header(z, name):
    with z.open(name) as f:
        version = np.lib.format.read_magic(f)
        read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = read(f)
    return tuple(shape), np.dtype(dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", default=str(C.FEAT_ROOT))
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    d = C.feat_dir(a.ckpt, a.root)
    clips = C.expected_clips()
    missing, bad, hashes, shapes, nbytes = [], [], set(), set(), 0
    for clip in clips:
        p = d / f"{clip}.npz"
        if not p.exists():
            missing.append(clip)
            continue
        try:
            nbytes += p.stat().st_size
            with zipfile.ZipFile(p) as z:
                sg, dg = header(z, "feat_global.npy")
                sc, dc = header(z, "feat_grid4.npy")
            with np.load(p, allow_pickle=False) as f:
                meta = json.loads(str(f["meta_json"].item()))
                if a.full:
                    for k in ("feat_global", "feat_grid4"):
                        if not np.isfinite(f[k]).all():
                            raise ValueError(f"{k} nonfinite")
            L = len(meta["layers"])
            ok = (dg == np.float16 and dc == np.float16 and len(sg) == 4 and sg[:3] == (L, 1, 32)
                  and sc == (L, 1, 32, 16, sg[3]) and meta.get("clip_id") == clip)
            if not ok:
                bad.append((clip, str(sg), str(sc)))
            hashes.add(meta.get("protocol_hash"))
            shapes.add(sg)
        except Exception as e:
            bad.append((clip, type(e).__name__, str(e)[:100]))
    rep = {"ckpt": a.ckpt, "dir": str(d), "expected": len(clips), "present": len(clips) - len(missing),
           "missing": len(missing), "missing_first": missing[:5], "bad": len(bad), "bad_first": bad[:5],
           "protocol_hashes": sorted(map(str, hashes)), "global_shapes": sorted(map(list, shapes)),
           "bytes": nbytes, "full_check": a.full, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    complete = not missing and not bad and len(hashes) == 1 and len(shapes) == 1
    rep["status"] = "complete" if complete else "incomplete"
    print(json.dumps(rep))
    if complete:
        C.write_json(C.done_marker(a.ckpt, a.root), rep)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
