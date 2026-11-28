"""S2: frozen HF-transformers image encoders (DINOv2-B/14, MAE-B/16, I-JEPA-H/14).

Feature = mean over patch tokens (CLS / register excluded) of ``final_layernorm(hidden_state_k)``,
k = 1-based block index; the last block equals ``last_hidden_state`` (already layer-normed).
Intermediate layers get the same final LayerNorm (same convention as the original package
``layer_features.py``). Strict loading: every parameter of the instantiated model must come from
the checkpoint (missing_keys == []); unexpected keys (e.g. MAE decoder) are recorded.
"""

from __future__ import annotations

import torch


class HFImageEncoder(torch.nn.Module):
    def __init__(self, kind: str, path: str, layers: tuple[int, ...]):
        super().__init__()
        import transformers as tf

        cls = {"dinov2": tf.Dinov2Model, "mae": tf.ViTMAEModel, "ijepa": tf.IJepaModel}[kind]
        kw = {"mask_ratio": 0.0} if kind == "mae" else {}
        self.model, info = cls.from_pretrained(path, output_loading_info=True, **kw)
        self.loading_info = {k: list(v) for k, v in info.items()}
        if info["missing_keys"] or info.get("mismatched_keys"):
            raise RuntimeError(f"non-strict load {kind}: {info}")
        self.kind = kind
        cfg = self.model.config
        self.n_blocks = cfg.num_hidden_layers
        self.dim = cfg.hidden_size
        self.layers = tuple(layers)
        self.n_prefix = 0 if kind == "ijepa" else 1
        if kind == "dinov2":
            assert getattr(cfg, "num_register_tokens", 0) == 0
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.eval()

    @property
    def final_norm(self):
        return self.model.layernorm

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        kw = {}
        if self.kind == "mae":
            n = (x.shape[-1] // self.model.config.patch_size) ** 2
            kw["noise"] = torch.arange(n, device=x.device, dtype=torch.float32).expand(x.shape[0], n)
        out = self.model(pixel_values=x, output_hidden_states=True, **kw)
        hs = out.hidden_states
        assert len(hs) == self.n_blocks + 1
        res = {}
        for k in self.layers:
            h = out.last_hidden_state if k == self.n_blocks else self.final_norm(hs[k])
            res[f"L{k}"] = h[:, self.n_prefix:].mean(dim=1)
        if self.kind == "mae":
            assert torch.equal(out.ids_restore[0], torch.arange(out.ids_restore.shape[1], device=x.device))
        return res
