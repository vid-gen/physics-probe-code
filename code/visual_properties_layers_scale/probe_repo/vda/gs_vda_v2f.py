"""v2_fair single-frame extractor for VDA-B (Video-Depth-Anything-Base) (not in the shared registry; 00_extract calls it with --model gs_vda_v2f:vda_b).

* model / layers: adapter vda_gs.py (load('batch') + forward_tokens); candidate layers = the original package physics_vda_b_20261008
  extractor.py 4 branches (128-channel feature maps after the 4 temporal modules of the DPT temporal head):
    post_motion0_layer3_rn (28x28), post_motion1_layer4_rn (14x14), post_motion2_path4 (28x28), post_motion3_path3 (56x56).
* single-frame input (decided 2026-10-24): each image is forwarded independently as a video of length T=1 (temporal attention length 1, = official streaming first-frame path), not replicated to 32 frames;
  extract() supports a batch dimension (x: [B,1,3,S,S], samples independent), but the spec batch size is 1 (see below).
* geometry: same as other v2_fair rows -- white-background centred letterbox to a square, tv_bilinear_aa resize to the native side; ImageNet normalisation; 504 for both mass and material.
  native side: the official demo uses input_size=518 (37 patches), but at 518 the layer4_rn grid is 19 and does not divide 518, so v2 patch-occupancy pooling cannot be used;
  so the nearest usable side 504 is used (36 patches; the 4 branch grids 36/18/36/72 all divide 504; same as the MoGe-2 material side).
  The original Genesis package uses 384 valid + reflect 4 = 392; not reused for the single-frame experiments.
* numerics: fp32 weights, CUDA autocast fp16 (original package protocol), tf32 off, official PyTorch attention (no xformers). Batch size 1 (= original package numeric.batch=1; at 504, batch 16 vs batch 1 features differ by ~2e-3 relative due to fp16 batch dependence, so no batching).
* material validity position: post_motion0_layer3_rn (36x36 = DINOv2-B/14 token grid). exclude_from_invalid_union=True (as for the VAE rows:
  the frozen global drop set is unchanged); if this row has own invalid instances not in the drop set, the readout removes them additionally and marks "different pair set" (this material row is a sensitivity row only, not ranked).
"""
from __future__ import annotations
import os

import sys
from typing import Any, Dict, Optional

import torch

VDA_DIR = os.path.join(os.environ.get("PROBE_REPO", ""), "vda")
if VDA_DIR not in sys.path:
    sys.path.insert(0, VDA_DIR)

from mass_probe.v2_fair.common import ModelSpec

BRANCHES = ("post_motion0_layer3_rn", "post_motion1_layer4_rn", "post_motion2_path4", "post_motion3_path3")
SIDE = 504
CKPT = os.path.join(os.environ.get("MODEL_ROOT", ""), "misc/video_depth_anything_base_7231d0c/video_depth_anything_vitb.pth")

SPECS = {
    "vda_b": ModelSpec(
        name="vda_b", family="vda", input_side=SIDE, positions=BRANCHES, noise_grid=None,
        precision="fp32 weights + CUDA autocast fp16 (original package protocol); tf32 off", weights_dir=CKPT, env="diffusion_encoder",
        material_side=SIDE, resize="tv_bilinear_aa", batch_size=1, batch_size_material=1,
        model_dtype="float32", autocast_dtype="float16",
        extra={"tasks": ["mass136", "abo_material", "paco_material"], "validity_position": "post_motion0_layer3_rn",
               "num_layers": 4, "exclude_from_invalid_union": True, "executor": "v2_fair", "params_M": 114.5, "params_note": "full model 114.5M (DINOv2-B encoder 86.6M + temporal DPT head)",
               "hf_id": "depth-anything/Video-Depth-Anything-Base@7231d0c (video_depth_anything_vitb.pth sha256 775e578e…)",
               "repo_commit": "4f5ae23172ba60fd7bc11ef671cca678842c7072",
               "single_frame_input": "T=1 (each image is forwarded independently as a 1-frame video; not replicated to 32 frames)",
               "layer_source": "original package physics_vda_b_20261008/extractor.py BRANCHES (after the 4 temporal modules of the DPT temporal head, 128 channels)",
               "geometry_note": "v2 white-background letterbox -> 504 (nearest usable side to the official 518; at 518 the layer4_rn grid 19 does not divide); original Genesis package uses 384+reflect4=392"},
    ),
}


class VDAExtractor:
    def __init__(self, spec: ModelSpec, device: str = "cuda:0") -> None:
        import vda_gs as V

        self.V = V
        self.spec = spec
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise RuntimeError("VDA-B extraction requires CUDA (autocast fp16 protocol)")
        torch.cuda.set_device(self.device)
        self.model = V.load("batch", device=str(self.device))
        self.mean = V.MEAN.to(self.device)
        self.std = V.STD.to(self.device)
        self.positions = list(BRANCHES)
        self.last_globals: Dict[str, torch.Tensor] = {}
        self.meta: Dict[str, Any] = {
            "model": spec.name, "family": spec.family, "weights_dir": spec.weights_dir, "precision": spec.precision,
            "input_side": SIDE, "material_side": SIDE, "env": spec.env, "executor": "GS-R1",
            "adapter": f"{VDA_DIR}/vda_gs.py (load('batch') + forward_tokens)", "ckpt_sha256": V.CKPT_SHA,
            "repo_commit": V.REPO_COMMIT, "hf_revision": V.HF_REVISION,
            "single_frame_input": "T=1 per image; images stacked on batch dim [B,1,3,S,S]",
            "normalize": "ImageNet mean/std", "autocast": "float16", "tf32": False,
            "positions": {"post_motion0_layer3_rn": {"module": "head.scratch.layer3_rn", "grid": SIDE // 14, "dim": 128},
                          "post_motion1_layer4_rn": {"module": "head.scratch.layer4_rn", "grid": SIDE // 28, "dim": 128},
                          "post_motion2_path4": {"module": "head.motion_modules[2]", "grid": SIDE // 14, "dim": 128},
                          "post_motion3_path3": {"module": "head.motion_modules[3]", "grid": SIDE // 7, "dim": 128}},
        }

    def describe(self) -> Dict[str, Any]:
        return dict(self.meta)

    @torch.inference_mode()
    def extract(self, x: torch.Tensor, sigma: Optional[float] = None, seed: Optional[int] = None) -> Dict[str, torch.Tensor]:
        if x.ndim != 4 or x.shape[1] != 3 or x.shape[-1] != SIDE or x.shape[-2] != SIDE:
            raise ValueError(f"expected [B,3,{SIDE},{SIDE}], got {tuple(x.shape)}")
        b = x.shape[0]
        xn = (x.to(self.device, torch.float32) - self.mean) / self.std
        feats, _depth = self.V.forward_tokens(self.model, xn[:, None], include_encoder=False)
        out = {}
        for p in self.positions:
            t = feats[p]
            if t.shape[0] != b:
                raise RuntimeError(f"{p}: batch {t.shape[0]} != {b}")
            out[p] = t.permute(0, 2, 3, 1).contiguous().float()
        return out

    def close(self) -> None:
        del self.model
        torch.cuda.empty_cache()


def build(spec: ModelSpec, device: str = "cuda:0") -> VDAExtractor:
    return VDAExtractor(spec, device)
