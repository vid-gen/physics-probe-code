"""v2_fair 提取器：VGGT-1B 单帧。

与 v1 的对应（features/vggt_adapter.py VGGTBackbone、scripts/66、67）：
* 权重 HF facebook/VGGT-1B@860abec model.safetensors（sha256 f164acf6…），代码 facebookresearch/vggt@a288dd0
  （v1 留存源码 $ROOT/diffusion_encoder/logs/v1/vggt_src，build 时加入 sys.path）；只建 Aggregator，strict 载入。
* 全 fp32、autocast 关闭、TF32 关闭（v1 strict_fp32=True）；输入 RGB [0,1]，Aggregator 内部做 ImageNet 归一化。
* 候选位置与 v1 完全一致：{enc, L6, L12, L18, L24}（plan §1.5）：
  - enc = patch encoder（DINOv2 ViT-L/14 reg4）``x_norm_patchtokens``（经 final LayerNorm，1024 维）；
  - L6/L12/L18/L24 = aggregator 第 k 个 block-pair 输出 cat(frame, global)（2048 维），去掉前 5 个特殊 token，**无 final norm**。
* 输入：common 给的方形 [0,1] 张量（v1 质量 518 -> 37x37）。
"""

from __future__ import annotations

from typing import Any

import torch

from mass_probe.v2_fair.models import _e_b_base as base

VGGT_REV = "860abec7937da0a4c03c41d3c269c366e82abdf9"
VGGT_DIR = base.HF_HUB_DIR / "models--facebook--VGGT-1B" / "snapshots" / VGGT_REV
VGGT_POSITIONS = ("enc", "L6", "L12", "L18", "L24")
VGGT_AGG_LAYER_INDEX = {"L6": 5, "L12": 11, "L18": 17, "L24": 23}
VGGT_DIMS = {"enc": 1024, "L6": 2048, "L12": 2048, "L18": 2048, "L24": 2048}
PATCH_START_IDX = 5

SPECS = {
    "vggt_1b": base.make_spec(
        name="vggt_1b", family="vggt", input_side=518, num_layers=24, positions=VGGT_POSITIONS,
        precision="fp32 权重、无 autocast、TF32 关闭", weights_dir=str(VGGT_DIR), env="diffusion_encoder",
        material_side=518, resize="tv_bilinear_aa", batch_size=8, batch_size_material=8,
        model_dtype="float32", autocast_dtype=None,
        extra={"v1_resize": "质量：letterbox 方形 uint8 bilinear+antialias 到 518（v1 66 用 build_rgb_transform），= tv_bilinear_aa；"
                            "材质 v1 短边 518 保纵横比，v2 letterbox 方形 518",
               "patch_size": 14, "hf_id": f"facebook/VGGT-1B@{VGGT_REV}", "vggt_commit": "a288dd0"},
    ),
}


class VGGTExtractor(base.HookedExtractor):
    def __init__(self, spec: Any, device: str | torch.device = "cuda:0") -> None:
        super().__init__(spec, device)
        base.add_third_party_paths()
        from safetensors.torch import load_file
        from vggt.models.aggregator import Aggregator

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        wd = base.spec_get(spec, "weights_dir")
        agg = Aggregator(img_size=518, patch_size=14, embed_dim=1024)
        sd = load_file(f"{wd}/model.safetensors")
        agg_sd = {k[len("aggregator."):]: v for k, v in sd.items() if k.startswith("aggregator.")}
        n_agg = len(agg_sd)
        agg.load_state_dict(agg_sd, strict=True)
        del sd, agg_sd
        agg = agg.to(self.device).to(torch.float32).eval().requires_grad_(False)
        if int(agg.patch_start_idx) != PATCH_START_IDX:
            raise RuntimeError(f"unexpected patch_start_idx {agg.patch_start_idx}")
        agg.cached_layer_indices = set(VGGT_AGG_LAYER_INDEX.values())
        self.agg = agg
        self.patch = 14
        self.positions = list(VGGT_POSITIONS)
        self.last_globals: dict[str, torch.Tensor] = {}

        def _hook(_m, _inp, out):
            self._captured["enc"] = out["x_norm_patchtokens"]
            self._captured["enc_cls"] = out["x_norm_clstoken"]

        self._hooks.append(agg.patch_embed.register_forward_hook(_hook))
        self.meta.update(
            {
                "module": "vggt.models.aggregator.Aggregator（heads 不载入）",
                "n_aggregator_tensors_loaded_strict": n_agg,
                "model_dtype": "float32",
                "autocast_dtype": None,
                "tf32_disabled": True,
                "normalize": "Aggregator 内部 ImageNet mean/std（外部不归一化）",
                "frames_per_forward": 1,
                "globals": "enc: x_norm_clstoken；L*: camera token（与 v1 cls 同）",
                "positions": {
                    "enc": {"final_norm": True, "dim": 1024,
                            "def": "patch encoder x_norm_patchtokens（DINOv2 final LayerNorm，与 v1 enc 同）"},
                    **{p: {"final_norm": False, "dim": 2048, "agg_index_0based": i,
                           "def": f"aggregator block-pair {i + 1} 输出 cat(frame, global)，去前 5 个特殊 token，无 final norm（与 v1 同）"}
                       for p, i in VGGT_AGG_LAYER_INDEX.items()},
                },
            }
        )

    @torch.inference_mode()
    def extract(self, x: torch.Tensor, sigma: float | None = None, seed: int | None = None) -> dict[str, torch.Tensor]:
        base.check_input(x, self.allowed_sides, self.patch)
        b, _, h, w = x.shape
        gh, gw = h // self.patch, w // self.patch
        n = gh * gw
        self._captured.clear()
        with torch.autocast(device_type=self.device.type, enabled=False):
            out_list, psi = self.agg(x.to(self.device, torch.float32)[:, None])
        if int(psi) != PATCH_START_IDX:
            raise RuntimeError(f"patch_start_idx {psi}")
        out: dict[str, torch.Tensor] = {}
        enc = self._captured["enc"]
        if tuple(enc.shape) != (b, n, 1024):
            raise RuntimeError(f"enc {tuple(enc.shape)}")
        out["enc"] = enc.reshape(b, gh, gw, 1024).to(torch.float32).clone()
        self.last_globals = {"enc": self._captured["enc_cls"].reshape(b, 1024).to(torch.float32).clone()}
        for p, i in VGGT_AGG_LAYER_INDEX.items():
            t = out_list[i]
            if t is None or tuple(t.shape) != (b, 1, PATCH_START_IDX + n, 2048):
                raise RuntimeError(f"{p}: {None if t is None else tuple(t.shape)}")
            out[p] = t[:, 0, PATCH_START_IDX:].reshape(b, gh, gw, 2048).to(torch.float32).clone()
            self.last_globals[p] = t[:, 0, 0].to(torch.float32).clone()
        del out_list
        self._captured.clear()
        return out


def build(spec: Any, device: str | torch.device = "cuda:0") -> VGGTExtractor:
    return VGGTExtractor(spec, device)
