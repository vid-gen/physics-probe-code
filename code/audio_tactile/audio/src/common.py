#!/usr/bin/env python
"""common.py — shared utilities for the BEATs material linear-probing project.

Provides:
  - project paths and canonical material list
  - deterministic seeding
  - manifest reading/validation (columns: clip_path, object_id, material; optional: domain)
  - a simple logger (stdout + optional file)
  - BEATs loading (pretrained or random-init) and the *validated* all-layer forward
    (re-implements the exact preprocessing of BEATs.extract_features but returns every
     layer output plus the patch-level padding mask), plus masked mean pooling.

Nothing here modifies existing modules; it only imports the BEATs package.
"""
import os
import sys
import json
import random
import logging
from typing import List, Optional, Tuple

import numpy as np

ROOT = (os.environ.get("OUTPUT_ROOT", ".") + "/audio_encoder")
OUTPUTS = os.path.join(ROOT, "outputs")
EMB_DIR = os.path.join(OUTPUTS, "emb")
SPLITS_DIR = os.path.join(OUTPUTS, "splits")
RESULTS_DIR = os.path.join(OUTPUTS, "results")
LOGS_DIR = os.path.join(OUTPUTS, "logs")

BEATS_DIR = (os.environ.get("MODEL_ROOT", ".") + "/hf/beats")
BEATS_CKPT = os.path.join(BEATS_DIR, "Bencr", "BEATs_iter3_plus_AS2M.pt")

MATERIALS: List[str] = ["Ceramic", "Glass", "Iron", "Plastic", "Polycarbonate", "Steel", "Wood"]

SR = 16000


def get_logger(name: str = "audioenc", logfile: Optional[str] = None) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if logfile is not None:
        os.makedirs(os.path.dirname(os.path.abspath(logfile)), exist_ok=True)
        fh = logging.FileHandler(logfile)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    logger.propagate = False
    return logger


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


REQUIRED_MANIFEST_COLS = ["clip_path", "object_id", "material"]


def read_manifest(path: str):
    """Read a manifest CSV. Requires clip_path, object_id, material.
    object_id is coerced to str (fake smoke ids may be strings, real ids ints).
    A 'domain' column is preserved if present (values e.g. 'of2' / 'of_real')."""
    import pandas as pd
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_MANIFEST_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"manifest {path} missing required columns: {missing}; has {list(df.columns)}")
    df = df.reset_index(drop=True)
    df["object_id"] = df["object_id"].astype(str)
    df["material"] = df["material"].astype(str)
    if "domain" not in df.columns:
        df["domain"] = ""
    else:
        df["domain"] = df["domain"].astype(str)
    return df


def _ensure_beats_on_path():
    if BEATS_DIR not in sys.path:
        sys.path.insert(0, BEATS_DIR)


def load_beats(random_init: bool = False, seed: int = 0, device: str = "cpu"):
    """Load BEATs. If random_init, build with torch.manual_seed(seed) and skip loading
    weights (matches src/verify_beats.py). Returns (model, cfg)."""
    import torch
    _ensure_beats_on_path()
    from BEATs import BEATs, BEATsConfig
    ckpt = torch.load(BEATS_CKPT, map_location="cpu", weights_only=False)
    cfg = BEATsConfig(ckpt["cfg"])
    if random_init:
        torch.manual_seed(seed)
        model = BEATs(cfg)
    else:
        model = BEATs(cfg)
        missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
        assert len(missing) == 0 and len(unexpected) == 0, \
            f"state_dict mismatch missing={len(missing)} unexpected={len(unexpected)}"
    model.eval()
    model = model.to(device)
    return model, cfg


def beats_all_layers(model, source, padding_mask):
    """Replicate BEATs.extract_features preprocessing exactly, but return EVERY layer
    output (patch-embed + 12 transformer layers = 13) plus the patch-level padding mask.
    source: [B, n_samples] float32 (16 kHz). padding_mask: [B, n_samples] bool (True=pad).
    Returns (outs, patch_pad):
        outs      : list of 13 tensors [B, T, 768]
        patch_pad : [B, T] bool (True = padding)  -- same as extract_features' 2nd return
    """
    import torch
    with torch.no_grad():
        fbank = model.preprocess(source)
        if padding_mask is not None:
            padding_mask = model.forward_padding_mask(fbank, padding_mask)
        fbank = fbank.unsqueeze(1)
        features = model.patch_embedding(fbank)
        features = features.reshape(features.shape[0], features.shape[1], -1).transpose(1, 2)
        features = model.layer_norm(features)
        if padding_mask is not None:
            padding_mask = model.forward_padding_mask(features, padding_mask)
        if model.post_extract_proj is not None:
            features = model.post_extract_proj(features)
        x = model.dropout_input(features)
        n_layers = len(model.encoder.layers)
        _, layer_results = model.encoder(x, padding_mask=padding_mask, layer=n_layers - 1)
        outs = [lr[0].transpose(0, 1).contiguous() for lr in layer_results]
    return outs, padding_mask


def masked_mean_pool(feat, pad):
    """feat [B,T,C]; pad [B,T] bool True=padding. -> [B,C] masked temporal mean."""
    mask = (~pad).float().unsqueeze(-1)
    denom = mask.sum(1).clamp(min=1.0)
    return (feat * mask).sum(1) / denom


def n_beats_layers() -> int:
    return 13


def ensure_dirs():
    for d in (OUTPUTS, EMB_DIR, SPLITS_DIR, RESULTS_DIR, LOGS_DIR):
        os.makedirs(d, exist_ok=True)
