"""R2-E: intermediate-layer patch-mean features of frozen Sparsh (forward hooks on blocks).

Layer k (1-based) = output of ``backbone.blocks[k - 1]``. Token layout of the Sparsh ViT
(``prepare_tokens_with_masks``): ``[register_0 .. register_{R-1}, patch_0 .. patch_{P-1}]``,
no CLS token (R = 1 for sparsh-dino-*; P = 196 at 224x224). For every requested layer:
    feature = mean over patch tokens of ``backbone.norm(block_output)[:, R:]``
i.e. the same final LayerNorm that produces ``x_norm_patchtokens`` for the last layer
(layer 12 via the hook therefore equals the cached ``<enc>_inmain_patch_mean.npy``).
``get_intermediate_layers`` is NOT used (its ``1 + num_register_tokens`` slicing assumes a
CLS token and would drop one patch).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from touch_probe.encoders import SparshEncoder
from touch_probe.features import DATA_ROOT, InMainDataset, set_fp32

LAYERS = (3, 6, 9)


def layer_feature_name(enc: str, layer: int) -> str:
    """Encoder name used in file names for an intermediate layer, e.g. sparsh-dino-base-L3."""
    return f"{enc}-L{layer}"


class LayerHookEncoder(torch.nn.Module):
    """Frozen Sparsh encoder returning patch-mean features of selected blocks (1-based)."""

    def __init__(self, name: str, layers: tuple[int, ...] | list[int]):
        super().__init__()
        self.enc = SparshEncoder(name)
        bb = self.enc.backbone
        if bb.chunked_blocks:
            raise ValueError("chunked blocks not supported")
        self.n_blocks = len(bb.blocks)
        self.layers = tuple(int(k) for k in layers)
        if any(k < 1 or k > self.n_blocks for k in self.layers):
            raise ValueError(f"layers must be in 1..{self.n_blocks}: {self.layers}")
        self.n_reg = int(bb.num_register_tokens)
        self._cache: dict[int, torch.Tensor] = {}
        self._handles = [bb.blocks[k - 1].register_forward_hook(self._hook(k)) for k in self.layers]
        self.eval()

    @property
    def backbone(self):
        return self.enc.backbone

    def _hook(self, layer: int):
        def fn(_module, _inp, out):
            if not isinstance(out, torch.Tensor):
                raise TypeError("block output is not a tensor")
            self._cache[layer] = out

        return fn

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> dict:
        """Returns {layer: [B, D] patch-mean after final norm, 'final': forward_features mean}."""
        self._cache.clear()
        bb = self.backbone
        out = bb.forward_features(x)
        n_tok = self.n_reg + out["x_norm_patchtokens"].shape[1]
        res: dict = {}
        for k in self.layers:
            h = self._cache[k]
            if h.shape[1] != n_tok:
                raise RuntimeError(f"layer {k}: {h.shape[1]} tokens, expected {n_tok}")
            res[k] = bb.norm(h)[:, self.n_reg:].mean(dim=1)
        res["final"] = out["x_norm_patchtokens"].mean(dim=1)
        self._cache.clear()
        return res


@torch.no_grad()
def manual_block_outputs(backbone, x: torch.Tensor) -> list[torch.Tensor]:
    """Explicit loop over blocks (no hooks): list of block outputs, index i = layer i + 1."""
    h = backbone.prepare_tokens_with_masks(x)
    outs = []
    for blk in backbone.blocks:
        h = blk(h)
        outs.append(h)
    return outs


@torch.no_grad()
def token_layout(backbone, x: torch.Tensor) -> dict:
    """Check where the register token sits in the token sequence fed to the blocks."""
    tokens = backbone.prepare_tokens_with_masks(x)
    n_reg = int(backbone.num_register_tokens)
    patches = backbone.patch_embed(x)
    pos = backbone.interpolate_pos_encoding(x.shape, x.dtype, device=x.device)
    reg = backbone.register_tokens.expand(x.shape[0], -1, -1)
    return {
        "n_tokens": int(tokens.shape[1]),
        "n_register": n_reg,
        "n_patch": int(patches.shape[1]),
        "has_cls_token": hasattr(backbone, "cls_token") and backbone.cls_token is not None,
        "register_first": bool(torch.equal(tokens[:, :n_reg], reg)),
        "patches_after_register": bool(torch.equal(tokens[:, n_reg:], patches + pos)),
        "register_not_last": bool(not torch.equal(tokens[:, -n_reg:], reg)),
    }


def extract_layers(
    index: pd.DataFrame,
    encoder_name: str,
    layers: tuple[int, ...],
    batch_size: int = 64,
    num_workers: int = 8,
    device: str = "cuda",
    data_root: Path = DATA_ROOT,
    log=print,
) -> tuple[dict, dict]:
    """Run the hook encoder over all index rows. Returns ({layer or 'final': [N, D]}, meta)."""
    set_fp32()
    enc = LayerHookEncoder(encoder_name, layers).to(device).eval()
    n, d = len(index), enc.enc.dim
    keys = [*layers, "final"]
    feats = {k: np.full((n, d), np.nan, dtype=np.float32) for k in keys}
    dl = DataLoader(InMainDataset(index, data_root), batch_size=batch_size, shuffle=False,
                    num_workers=num_workers, pin_memory=True, persistent_workers=False)
    seen = np.zeros(n, dtype=bool)
    t0, gpu = time.time(), 0.0
    for b, (x, idx) in enumerate(dl):
        x = x.to(device, non_blocking=True).float()
        idx = idx.numpy()
        torch.cuda.synchronize()
        ts = time.time()
        out = enc(x)
        torch.cuda.synchronize()
        gpu += time.time() - ts
        for k in keys:
            feats[k][idx] = out[k].float().cpu().numpy()
        seen[idx] = True
        if b % 50 == 0 or b == len(dl) - 1:
            log(f"batch {b + 1}/{len(dl)}  elapsed {time.time() - t0:.1f}s")
    if not seen.all():
        raise RuntimeError(f"{(~seen).sum()} rows never processed")
    for k, arr in feats.items():
        if not np.isfinite(arr).all():
            raise RuntimeError(f"non-finite features at layer {k}")
    meta = {"n_frames": n, "batch_size": batch_size, "num_workers": num_workers,
            "loop_seconds": time.time() - t0, "gpu_forward_seconds": gpu,
            "n_blocks": enc.n_blocks, "n_register": enc.n_reg, "layers": list(layers),
            "strict_load": {"missing": enc.enc.missing_keys,
                            "unexpected": enc.enc.unexpected_keys},
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    enc.remove_hooks()
    return feats, meta
