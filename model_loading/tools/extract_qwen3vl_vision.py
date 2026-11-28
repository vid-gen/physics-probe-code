"""Rebuild the vision-only Qwen3-VL weights used for feature extraction.

The vision tower (tensors 'model.visual.*', before and including the merger) is taken from the
official shard(s) of Qwen/Qwen3-VL-<size>-Instruct at the pinned revision, the 'model.visual.'
prefix is stripped, and the result is saved as vision_only.safetensors next to config.json,
preprocessor_config.json and video_preprocessor_config.json of the same revision.

  python extract_qwen3vl_vision.py --repo Qwen/Qwen3-VL-8B-Instruct \
      --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b --out ${MODEL_ROOT}/cache/venc_weights/qwen3vl_8b_vis

The original file was produced by byte-copying the same tensors with HTTP range requests; the
tensors are identical, the safetensors header (metadata/ordering) may differ, so the file sha256
can differ from MODEL_SOURCES.csv. load_check.py verifies a strict key/shape match.
"""
import argparse
import json
import os
import shutil

from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import save_file

PREFIX = "model.visual."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for f in ("config.json", "preprocessor_config.json", "video_preprocessor_config.json"):
        shutil.copy(hf_hub_download(a.repo, f, revision=a.revision), os.path.join(a.out, f))
    try:
        idx = json.load(open(hf_hub_download(a.repo, "model.safetensors.index.json", revision=a.revision)))
        shards = sorted({v for k, v in idx["weight_map"].items() if k.startswith(PREFIX)})
    except Exception:
        shards = ["model.safetensors"]
    tensors = {}
    for sh in shards:
        p = hf_hub_download(a.repo, sh, revision=a.revision)
        with safe_open(p, framework="pt") as f:
            for k in f.keys():
                if k.startswith(PREFIX):
                    tensors[k[len(PREFIX):]] = f.get_tensor(k)
    save_file(tensors, os.path.join(a.out, "vision_only.safetensors"),
              metadata={"format": "pt", "source": "%s@%s" % (a.repo, a.revision)})
    print("saved %d tensors from %s" % (len(tensors), ",".join(shards)))


if __name__ == "__main__":
    main()
