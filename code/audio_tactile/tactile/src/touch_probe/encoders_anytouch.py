"""S2: AnyTouch (github GeWu-Lab/AnyTouch; checkpoint Google Drive id 1L4jGUjIHNBMzOiD33Rv0jxWYKHBORD1R).

Model/weights exactly as the official linear-probe script (``main_probe.py`` with
``run_probe_TAG.sh`` flags ``--use_same_patchemb --use_sensor_token --load_from_align --pooling cls``):
``model/linear_probe.py::TactileProbe(args, AutoConfig(CLIP-ViT-L-14-DataComp.XL-s13B-b90K/config.json),
num_frames=1, add_time_attn=False, tube_size=1)``, weights via ``load_model_from_multi_clip`` (keys with
touch_model / touch_projection / sensor_token, 'touch_mae_model.' stripped; video_patch_embedding ->
touch_model.embeddings.patch_embedding); parameters absent from the checkpoint keep their init — we
record them (must be only the linear-probe ``head.*``, which we do not use).
Input: single frame, repeated 3x along time for the shared Conv3d patch embedding (official forward);
sensor token index 1 = DIGIT (SSVTP / TVL rows of ``dataloader/stage2_dataset.py``).
Official touch preprocessing (stage-2 / downstream datasets): PIL RGB -> Resize((224, 224)) -> ToTensor
-> ImageNet mean/std (no rotation, no background subtraction).
Features: ``cls`` = touch_projection(post_layernorm(CLS)) (official 'cls' pooling, 768-d);
``patch_mean`` = touch_projection(last_hidden_state)[:, 6:].mean (official 'global' pooling: drops CLS
and the 5 sensor tokens).
"""

from __future__ import annotations
import os

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torchvision import transforms

AT_DIR = Path((os.environ.get("OUTPUT_ROOT", ".") + "/tactile/work/third_party_b/AnyTouch"))
CKPT = Path((os.environ.get("OUTPUT_ROOT", ".") + "/tactile/work/weights/anytouch/checkpoint.pth"))
DIGIT_SENSOR = 1

OFFICIAL_TF = transforms.Compose([
    transforms.Resize(size=(224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class AnyTouchEncoder(torch.nn.Module):
    def __init__(self, ckpt: Path = CKPT):
        super().__init__()
        if str(AT_DIR) not in sys.path:
            sys.path.insert(0, str(AT_DIR))
        from transformers import AutoConfig
        from model.linear_probe import TactileProbe

        args = SimpleNamespace(use_sensor_token=True, use_same_patchemb=True, pooling="cls", dataset="material")
        config = AutoConfig.from_pretrained(str(AT_DIR / "CLIP-ViT-L-14-DataComp.XL-s13B-b90K/config.json"))
        torch.manual_seed(0)
        self.m = TactileProbe(args, config, 1, False, 1)
        sd = torch.load(str(ckpt), map_location="cpu", weights_only=False)["model"]
        new = {}
        for key, item in sd.items():
            if "touch_model" in key or "touch_projection" in key or "sensor_token" in key and "sensor_token_proj" not in key:
                new[key.replace("touch_mae_model.", "")] = copy.deepcopy(item)
            if "video_patch_embedding" in key:
                nk = key.replace("touch_mae_model.", "")
                new[nk.replace("video_patch_embedding", "touch_model.embeddings.patch_embedding")] = copy.deepcopy(item)
        self.filled_from_init = [k for k, _ in self.m.named_parameters() if k not in new]
        for k, v in self.m.named_parameters():
            if k not in new:
                new[k] = v
        res = self.m.load_state_dict(new, strict=True)
        self.missing_keys, self.unexpected_keys = list(res.missing_keys), list(res.unexpected_keys)
        self.n_ckpt_tensors = len(sd)
        del sd
        bad = [k for k in self.filled_from_init if not k.startswith("head.")]
        if bad:
            raise RuntimeError(f"encoder params not in checkpoint: {bad[:5]}")
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.dim = config.projection_dim
        self.eval()

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        m = self.m
        x = x.unsqueeze(1).repeat(1, 3, 1, 1, 1)
        st = torch.full((x.shape[0],), DIGIT_SENSOR, dtype=torch.long, device=x.device)
        o = m.touch_model(x, sensor_type=st)
        return {"cls": m.touch_projection(o.pooler_output),
                "patch_mean": m.touch_projection(o.last_hidden_state)[:, 6:, :].mean(dim=1)}
