# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.
"""Text-prompted segmentation for ABO catalog images."""
from __future__ import annotations

import os
import numpy as np


def build_sam3(model_path=None, device="cuda"):
    from transformers import Sam3Model, Sam3Processor

    path = model_path or os.getenv("SAM3_MODEL", "facebook/sam3")
    processor = Sam3Processor.from_pretrained(path)
    model = Sam3Model.from_pretrained(path).to(device).eval()
    return model, processor


def segment_by_text(
    image: np.ndarray,            # [H, W, 3] uint8 RGB（或 PIL.Image）
    text: str,                    # 品类 prompt，如 "shoe"
    model,
    processor,
    score_threshold: float = 0.5,
    mask_threshold: float = 0.5,
    device: str | None = None,
) -> list[dict]:
    """返回按 score 降序的实例列表 [{"mask":[H,W]float32 0/1, "score":float}, ...]。"""
    import torch
    from PIL import Image

    pil = Image.fromarray(image) if isinstance(image, np.ndarray) else image
    inputs = processor(images=pil, text=text, return_tensors="pt").to(device or model.device)
    with torch.no_grad():
        outputs = model(**inputs)
    res = processor.post_process_instance_segmentation(
        outputs,
        threshold=score_threshold,
        mask_threshold=mask_threshold,
        target_sizes=inputs.get("original_sizes").tolist(),
    )[0]

    scores = [float(s) for s in res["scores"]]
    out: list[dict] = []
    for i, sc in enumerate(scores):
        mb = res["masks"][i]
        mb = mb.cpu().numpy() if hasattr(mb, "cpu") else np.asarray(mb)
        out.append({"mask": (mb > 0.5).astype(np.float32), "score": sc})
    out.sort(key=lambda d: -d["score"])
    return out
