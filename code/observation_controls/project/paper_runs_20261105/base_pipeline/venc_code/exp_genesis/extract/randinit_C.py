"""Random-weight (untrained) variants for P1-1 (an earlier pipeline stage, paper_runs_20261105).

Definition used everywhere in C: the architecture is constructed exactly as for the pretrained row, but the checkpoint
is NOT loaded; parameters keep the model's own constructor initialisation (HF `_init_weights` for DINOv3 via
`from_config`; VGGT Aggregator / DINOv2 patch-embed constructor init; V-JEPA2.1 repo VisionTransformer
constructor init), with torch.manual_seed(RANDOM_SEED) immediately before construction. Everything else (input
resize/normalisation, layers, hooks, pooling, dtype) is identical to the pretrained row.

Usage: call patch_<family>() BEFORE the encoder is built.
"""
from __future__ import annotations

import sys

RANDOM_SEED = 0
DESCRIPTION = ("random init: architecture built as pretrained row, checkpoint not loaded, constructor/HF "
               f"_init_weights init, torch.manual_seed({RANDOM_SEED}) before construction")


def patch_dinov3_hf(seed: int = RANDOM_SEED):
    """mass_probe.features.dinov3_adapter: AutoModel.from_pretrained(dir, dtype=..) -> from_config(config)."""
    import torch
    import transformers
    import mass_probe.features.dinov3_adapter as A

    real = transformers.AutoModel

    class _RandomAutoModel:
        @staticmethod
        def from_pretrained(path, **kw):
            cfg = transformers.AutoConfig.from_pretrained(path, local_files_only=True)
            if kw.get("attn_implementation"):
                cfg._attn_implementation = kw["attn_implementation"]
            torch.manual_seed(seed)
            model = real.from_config(cfg)
            dtype = kw.get("dtype") or kw.get("torch_dtype")
            if dtype is not None:
                model = model.to(dtype)
            model._c_random_init = DESCRIPTION
            return model

    A.AutoModel = _RandomAutoModel
    return DESCRIPTION


def patch_vggt(seed: int = RANDOM_SEED):
    """VGGT Aggregator: seed before construction, skip load_state_dict (weights file is still read, then dropped)."""
    import torch
    from mass_probe.v2_fair.models import vggt as V
    base = V.base
    base.add_third_party_paths()
    from vggt.models.aggregator import Aggregator
    if getattr(Aggregator, "_c_random_patched", False):
        return DESCRIPTION
    init = Aggregator.__init__

    def __init__(self, *a, **k):
        torch.manual_seed(seed)
        init(self, *a, **k)

    def load_state_dict(self, sd, strict=True, assign=False):
        return torch.nn.modules.module._IncompatibleKeys([], [])

    Aggregator.__init__ = __init__
    Aggregator.load_state_dict = load_state_dict
    Aggregator._c_random_patched = True
    return DESCRIPTION


def patch_vjepa21(seed: int = RANDOM_SEED):
    """release_video_encoders venc.vjepa.VJEPA21._load: same constructor call, real (seeded) init, no checkpoint."""
    import torch
    from venc import vjepa as VJ

    def _load(self):
        s = self.static
        sys.dont_write_bytecode = True
        if str(VJ.VJEPA_REPO) not in sys.path:
            sys.path.insert(0, str(VJ.VJEPA_REPO))
        from app.vjepa_2_1.models import vision_transformer as vit21
        torch.manual_seed(seed)
        enc = getattr(vit21, s['arch'])(
            img_size=(384, 384), patch_size=16, num_frames=64, tubelet_size=2, use_rope=True, use_sdpa=True,
            use_silu=False, wide_silu=True, uniform_power=False, img_temporal_dim_size=1, interpolate_rope=True,
            modality_embedding=True, n_output_distillation=1)
        assert tuple(enc.patch_embed.proj.kernel_size) == (2, 16, 16)
        assert enc.handle_nonsquare_inputs and enc.use_rope and enc.blocks[0].attn.interpolate_rope
        assert len(enc.blocks) == s['n_layers'] and enc.embed_dim == s['dim']
        enc.eval().requires_grad_(False).to(self.device, dtype=self.dtype)
        self.encoder, self.blocks = enc, enc.blocks
        self.load_info = dict(loader=f'repo app/vjepa_2_1 {s["arch"]} @{VJ.VJEPA_REPO_COMMIT[:7]} RANDOM INIT (no ckpt)',
                              random_init=DESCRIPTION)

    VJ.VJEPA21._load = _load
    return DESCRIPTION
