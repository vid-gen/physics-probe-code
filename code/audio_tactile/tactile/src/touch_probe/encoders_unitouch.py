"""S2: UniTouch touch encoder (HF chfeng/Touch-LLM ``last_new.ckpt``; code github cfeng16/UniTouch).

Model = ``ImageBind/models/x2touch_model_part.py::ImageBindModel`` touch branch only
(``modality_list=['touch']``, touch_embed_dim=1024, 24 blocks, 16 heads, out_embed_dim=1024 as in
``x2touch``): PadIm2Video(repeat 2) + Conv3d(2,14,14) stem, CLS + 256 patches, learnable pos-embed,
trunk without pre-LN, add_bias_kv; head = LayerNorm -> CLS -> Linear(1024,1024, no bias);
postprocessor = L2-normalise * logit scale.
Weights: ckpt['state_dict'] keys ``model.<...>`` (the official loader strips 6 chars); we keep only
``modality_*.touch.*`` and load strict=True into the touch-only model (official code loads the full
multi-modal model with strict=False; touch keys are identical).
Official preprocessing (``ImageBind/data.py::load_and_transform_vision_data``): PIL RGB ->
Resize(224, bicubic, shorter side) -> CenterCrop(224) -> ToTensor -> CLIP mean/std. No sensor token in
this release.
Features: ``head`` = official embedding (forward with normalize=True: L2-normed * logit scale);
``patch_mean`` = mean over the 256 patch tokens of head-LayerNorm(trunk output).
"""

from __future__ import annotations
import os

import sys
from pathlib import Path

import torch
from torchvision import transforms

UT_DIR = Path((os.environ.get("OUTPUT_ROOT", ".") + "/tactile/work/third_party_b/UniTouch"))
CKPT = Path((os.environ.get("OUTPUT_ROOT", ".") + "/tactile/work/weights/unitouch/last_new.ckpt"))
TOUCH_SD = CKPT.parent / "unitouch_touch_only_state_dict.pt"

OFFICIAL_TF = transforms.Compose([
    transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711)),
])


def touch_state_dict() -> dict:
    if TOUCH_SD.exists():
        return torch.load(str(TOUCH_SD), map_location="cpu", weights_only=True)
    ck = torch.load(str(CKPT), map_location="cpu", mmap=True, weights_only=True)
    sd = {k[6:]: v.clone() for k, v in ck["state_dict"].items() if ".touch." in k or k.endswith(".touch")}
    assert all(k.startswith("modality_") for k in sd), [k for k in sd if not k.startswith("modality_")][:3]
    torch.save(sd, str(TOUCH_SD))
    return sd


class UniTouchEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        if str(UT_DIR) not in sys.path:
            sys.path.insert(0, str(UT_DIR))
        from ImageBind.models.x2touch_model_part import ImageBindModel, ModalityType

        self.MT = ModalityType
        self.model = ImageBindModel(vision_embed_dim=1280, vision_num_blocks=32, vision_num_heads=16,
                                    text_embed_dim=1024, text_num_blocks=24, text_num_heads=16,
                                    out_embed_dim=1024, modality_list=["touch"])
        sd = touch_state_dict()
        res = self.model.load_state_dict(sd, strict=True)
        self.missing_keys, self.unexpected_keys = list(res.missing_keys), list(res.unexpected_keys)
        self.n_ckpt_tensors = len(sd)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.dim = 1024
        self.eval()

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        m, T = self.model, self.MT.TOUCH
        pre = m.modality_preprocessors[T](**{T: x})
        tok = m.modality_trunks[T](**pre["trunk"])
        head = m.modality_heads[T]
        emb = m.modality_postprocessors[T](head(tok, **pre["head"]))
        ln = head[0](tok)
        return {"head": emb, "patch_mean": ln[:, 1:].mean(dim=1)}

    @torch.no_grad()
    def official_forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model({self.MT.TOUCH: x})[self.MT.TOUCH]
