"""Instantiate each backbone with the paper's loading configuration, load its weights with
key matching checked, run one forward pass on a tiny input and record output shapes/statistics.

Usage:
  python load_check.py --area <area> [--models key1,key2] [--device cpu|cuda] [--out load_records]

Each area module loaders/<area>.py defines
  MODELS = {model_key: fn(cfg: dict, device: str) -> dict}
where cfg is configs/<area>.json[model_key]. The function returns a record with at least
  load (output of common.strict_load or an equivalent dict), input (shape/description),
  outputs ({name: common.tensor_stats(...)}), n_params.
Environment variables: MODEL_ROOT, HF_HUB_CACHE_DIRS (see common.py).
"""
import argparse
import importlib
import json
import os
import platform
import re
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import common


_ABS = re.compile(r"(?:/[^/\s'\",:]+){2,}/([^/\s'\",:]+)")


def scrub(text):
    """Replace absolute paths in error messages by <path>/<basename> so records stay location-free."""
    return _ABS.sub(lambda m: "<path>/" + m.group(1), text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--area", required=True)
    ap.add_argument("--models", default="")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=os.path.join(HERE, "load_records"))
    ap.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "4")))
    args = ap.parse_args()

    import torch
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)

    with open(os.path.join(HERE, "configs", args.area + ".json")) as f:
        cfgs = json.load(f)
    mod = importlib.import_module("loaders." + args.area)
    keys = [k for k in args.models.split(",") if k] or list(mod.MODELS)
    summary = []
    for key in keys:
        t0 = time.time()
        rec = {"model_key": key, "area": args.area, "device": args.device}
        try:
            out = mod.MODELS[key](cfgs[key], args.device)
            rec.update(out)
            rec["status"] = "ok" if rec.get("load", {}).get("strict_match", False) else "loaded_with_key_mismatch"
        except Exception as e:
            rec["status"] = "error"
            rec["error"] = scrub("%s: %s" % (type(e).__name__, e))
            rec["traceback_tail"] = [scrub(x) for x in traceback.format_exc().splitlines()[-6:]]
        rec["seconds"] = round(time.time() - t0, 1)
        rec["env"] = {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "conda_env": os.path.basename(os.environ.get("CONDA_PREFIX", "")),
        }
        common.write_record(args.out, key, rec)
        summary.append((key, rec["status"], rec["seconds"]))
        print("[load_check]", key, rec["status"], rec["seconds"], "s", flush=True)
        try:
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
