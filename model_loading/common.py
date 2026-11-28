"""Shared helpers for model_loading: weight resolution and load-record utilities.

Weight locators used in MODEL_SOURCES.csv and configs/<area>.json:
  hf:<org>/<repo>@<revision>:<path/in/repo>   Hugging Face Hub file at an exact commit.
  url:<https url>                              Direct download (stored under MODEL_ROOT, see `local`).
  model_root:<relative/path>                   File below the MODEL_ROOT directory.
  release:<relative/path>                      File shipped in this release (relative to the release root).
  pip:<package>==<version>                     Weights shipped inside / fetched by a pip package.

HF files are first searched in the hub cache directories listed in HF_HUB_CACHE_DIRS
(colon-separated; default: HF_HUB_CACHE or ~/.cache/huggingface/hub), then downloaded
with huggingface_hub at the pinned revision unless HF_HUB_OFFLINE=1.
"""
import json
import os
import time


def hub_cache_dirs():
    dirs = os.environ.get("HF_HUB_CACHE_DIRS")
    if dirs:
        return [d for d in dirs.split(":") if d]
    d = os.environ.get("HF_HUB_CACHE")
    if d:
        return [d]
    hf_home = os.environ.get("HF_HOME", os.path.join(os.path.expanduser("~"), ".cache", "huggingface"))
    return [os.path.join(hf_home, "hub")]


def parse_locator(loc):
    kind, _, rest = loc.partition(":")
    if kind == "hf":
        repo_rev, _, fname = rest.partition(":")
        repo, _, rev = repo_rev.partition("@")
        return {"kind": "hf", "repo": repo, "revision": rev, "filename": fname}
    if kind == "model_root":
        return {"kind": "model_root", "path": rest}
    if kind == "release":
        return {"kind": "release", "path": rest}
    if kind == "url":
        return {"kind": "url", "url": rest}
    if kind == "pip":
        return {"kind": "pip", "spec": rest}
    raise ValueError("unknown locator: %s" % loc)


def hf_snapshot_dir(repo, revision):
    folder = "models--" + repo.replace("/", "--")
    for d in hub_cache_dirs():
        p = os.path.join(d, folder, "snapshots", revision)
        if os.path.isdir(p):
            return p
    return None


def resolve(loc, download=True):
    """Return a local filesystem path for a locator (or None if it cannot be resolved)."""
    info = parse_locator(loc)
    if info["kind"] == "model_root":
        root = os.environ.get("MODEL_ROOT", "")
        p = os.path.join(root, info["path"])
        return p if os.path.exists(p) else None
    if info["kind"] == "release":
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        p = os.path.join(root, info["path"])
        return p if os.path.exists(p) else None
    if info["kind"] == "hf":
        snap = hf_snapshot_dir(info["repo"], info["revision"])
        if snap is not None:
            p = os.path.join(snap, info["filename"])
            if os.path.exists(p):
                return p
        if download and os.environ.get("HF_HUB_OFFLINE", "0") != "1":
            from huggingface_hub import hf_hub_download
            return hf_hub_download(info["repo"], info["filename"], revision=info["revision"])
        return None
    return None


def resolve_hf_dir(repo, revision, download=True):
    """Local snapshot directory of an HF repo at an exact revision."""
    snap = hf_snapshot_dir(repo, revision)
    if snap is not None:
        return snap
    if download and os.environ.get("HF_HUB_OFFLINE", "0") != "1":
        from huggingface_hub import snapshot_download
        return snapshot_download(repo, revision=revision)
    return None


def model_root_path(rel):
    return os.path.join(os.environ.get("MODEL_ROOT", ""), rel)



def tensor_stats(t):
    import torch
    x = t.detach().float()
    return {
        "shape": list(t.shape),
        "dtype": str(t.dtype).replace("torch.", ""),
        "mean": float(x.mean()),
        "std": float(x.std()) if x.numel() > 1 else 0.0,
        "min": float(x.min()),
        "max": float(x.max()),
        "finite": bool(torch.isfinite(x).all()),
    }


def strict_load(module, state_dict, allow_missing=(), allow_unexpected=()):
    """load_state_dict(strict=False) and report missing/unexpected keys.

    Keys matching any prefix in allow_missing / allow_unexpected (documented in the config,
    e.g. heads that are not used for feature extraction) are listed separately and do not
    count as a strict-match failure.
    """
    res = module.load_state_dict(state_dict, strict=False)
    missing = list(res.missing_keys)
    unexpected = list(res.unexpected_keys)

    def split(keys, prefixes):
        ok = [k for k in keys if any(k.startswith(p) for p in prefixes)]
        bad = [k for k in keys if k not in ok]
        return ok, bad

    miss_ok, miss_bad = split(missing, allow_missing)
    unex_ok, unex_bad = split(unexpected, allow_unexpected)
    return {
        "n_keys_in_checkpoint": len(state_dict),
        "missing_keys": miss_bad,
        "unexpected_keys": unex_bad,
        "allowed_missing_keys": miss_ok,
        "allowed_unexpected_keys": unex_ok,
        "strict_match": len(miss_bad) == 0 and len(unex_bad) == 0,
    }


def write_record(out_dir, model_key, record):
    os.makedirs(out_dir, exist_ok=True)
    record = dict(record)
    record.setdefault("model_key", model_key)
    record.setdefault("timestamp_utc", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    p = os.path.join(out_dir, model_key + ".json")
    with open(p, "w") as f:
        json.dump(record, f, indent=1, sort_keys=True)
    return p
