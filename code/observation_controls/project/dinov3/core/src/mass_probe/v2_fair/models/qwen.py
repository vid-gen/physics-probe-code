"""v2_fair 提取器：Qwen2.5-VL-7B 视觉塔。

与 v1 的对应（features/qwen_vision_adapter.py、scripts/44_extract_abo_qwen_features.py）：
* 只建视觉塔 Qwen2_5_VisionTransformerPretrainedModel，从分片 safetensors 读 ``visual.*``（不实例化 7B LLM）。
* bf16 权重 + bf16 autocast（v1 44_qwen:115）。
* 表示 = premerge：block 输出（1280 维、patch 14 网格），merger 之前、**无 final norm**（Qwen 视觉塔没有 post-norm；
  merger 内的 ln_q 属于 merger）。v1 只取末层 L32；v2 候选层 = common.candidate_layers(32) = {8,16,24,32}，
  同一次前向用 hook 抓 blocks[k-1] 的输出，全部 ``final_norm=False``（与 v1 末层同一取法）。
* token 顺序：块输出是 window 顺序（按 2x2 merge unit 重排），用 get_vision_window_index 的逆排列还原到
  行优先 [gh, gw] 网格（与 v1 build_premerge_grid 相同）；批内多图时 window_index 带图像偏移，整体逆排列后按图切分。
* 输入：common 给出的方形 [0,1] 张量（边长 = input_side，须为 28 的倍数）；本模块按处理器的 image_mean/std 归一化，
  再调用处理器自己的 ``patchify``（temporal_patch_size=2 复制帧），与 v1 处理器在 min=max_pixels=side² 下的输出一致
  （处理器在该设置下 resize 为恒等；单测核对）。
"""

from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Any

import torch

from mass_probe.v2_fair.models import _e_b_base as base

MS = base.MODELSCOPE_DIR

SPECS = {
    "qwen25vl_7b_vision": base.make_spec(
        name="qwen25vl_7b_vision", family="qwen", input_side=252, num_layers=32,
        precision="bf16 权重 + bf16 autocast",
        weights_dir=f"{MS}/Qwen--Qwen2.5-VL-7B-Instruct/snapshots/master", env="diffusion_encoder",
        material_side=504, resize="pil_bicubic", batch_size=16, batch_size_material=8,
        model_dtype="bfloat16", autocast_dtype="bfloat16",
        extra={"patch_size": 14, "multiple": 28, "hf_id": "Qwen/Qwen2.5-VL-7B-Instruct",
               "v1_resize": "质量：letterbox 方形 PIL BICUBIC 到 252（v1 44_qwen:66-68），= pil_bicubic；"
                            "材质 v1 为短边 504 保纵横比（处理器 smart_resize），v2 改为 letterbox 方形 504",
               "material_side_note": "材质边长取 v1 材质原生 504（待裁定是否与质量统一为 252）"},
    ),
}


class QwenExtractor(base.HookedExtractor):
    def __init__(self, spec: Any, device: str | torch.device = "cuda:0") -> None:
        super().__init__(spec, device)
        from safetensors import safe_open
        from transformers import AutoConfig, AutoImageProcessor
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel

        wd = Path(str(base.spec_get(spec, "weights_dir")))
        self.model_dtype = torch.bfloat16
        cfg = AutoConfig.from_pretrained(str(wd))
        vcfg = cfg.vision_config
        model = Qwen2_5_VisionTransformerPretrainedModel._from_config(vcfg, dtype=self.model_dtype)
        shards = sorted(glob.glob(str(wd / "model-*-of-*.safetensors"))) or sorted(glob.glob(str(wd / "*.safetensors")))
        index_file = wd / "model.safetensors.index.json"
        if index_file.is_file():
            wm = json.loads(index_file.read_text())["weight_map"]
            need = sorted({v for k, v in wm.items() if k.startswith("visual.")})
            shards = [str(wd / s) for s in need]
        state: dict[str, torch.Tensor] = {}
        for shard in shards:
            with safe_open(shard, framework="pt", device="cpu") as fh:
                for key in fh.keys():
                    if key.startswith("visual."):
                        state[key[len("visual."):]] = fh.get_tensor(key).to(self.model_dtype)
        missing, unexpected = model.load_state_dict(state, strict=False)
        real_missing = [k for k in missing if "inv_freq" not in k]
        if real_missing or unexpected:
            raise RuntimeError(f"Qwen visual 权重不全：missing={real_missing[:5]} unexpected={unexpected[:5]}")
        self.n_visual_tensors = len(state)
        del state
        model.eval().requires_grad_(False)
        self.model = model.to(self.device)
        self.processor = AutoImageProcessor.from_pretrained(str(wd))
        self.patch = int(vcfg.patch_size)
        self.merge = int(vcfg.spatial_merge_size)
        self.tps = int(vcfg.temporal_patch_size)
        self.window_size = int(vcfg.window_size)
        self.embed_dim = int(vcfg.hidden_size)
        self.num_layers = int(vcfg.depth)
        self.layer_idx = base.candidate_layer_numbers(self.num_layers)
        self.positions = [base.layer_pos_name(k) for k in self.layer_idx]
        self.register_layer_hooks({p: self.model.blocks[k - 1] for p, k in zip(self.positions, self.layer_idx)})
        mean = [float(v) for v in self.processor.image_mean]
        std = [float(v) for v in self.processor.image_std]
        self.mean = torch.tensor(mean, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=self.device).view(1, 3, 1, 1)
        self.meta.update(
            {
                "model_class": type(self.model).__name__,
                "processor_class": type(self.processor).__name__,
                "embed_dim": self.embed_dim,
                "num_layers": self.num_layers,
                "patch_size": self.patch,
                "merge_size": self.merge,
                "temporal_patch_size": self.tps,
                "window_size": self.window_size,
                "image_mean": mean,
                "image_std": std,
                "n_visual_tensors": self.n_visual_tensors,
                "model_dtype": "bfloat16",
                "autocast_dtype": "bfloat16",
                "representation": "premerge（merger 之前的 block 输出，1280 维，patch14 网格）",
                "forward": "逐图前向（batch=1，与 v1 相同；批内拼接在 bf16 下 L32 相对差 ~0.1，见 S0）",
                "positions": {
                    p: {"block_1based": k, "final_norm": False,
                        "def": f"blocks[{k - 1}] 输出（window 顺序还原为行优先网格），无 final norm（与 v1 L32 同取法）",
                        "dim": self.embed_dim}
                    for p, k in zip(self.positions, self.layer_idx)
                },
            }
        )

    @torch.inference_mode()
    def extract(self, x: torch.Tensor, sigma: float | None = None, seed: int | None = None) -> dict[str, torch.Tensor]:
        """逐图前向（与 v1 batch=1 逐位一致，且结果不依赖同批的其他图）。

        批内多图拼成一个序列（cu_seqlens 分段）在数学上等价，但 Qwen 视觉塔有极大激活值（L32 |x| 达 ~1e4），
        bf16 GEMM 形状不同导致的舍入差在 L32 达到相对 L2 ~0.1（S0 实测），故固定为逐图前向。
        """
        base.check_input(x, self.allowed_sides, self.patch * self.merge)
        outs = [self._extract_one(x[i : i + 1]) for i in range(x.shape[0])]
        return {p: torch.cat([o[p] for o in outs]) for p in self.positions}

    def _extract_one(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        from transformers.vision_utils import get_vision_window_index

        b, _, h, w = x.shape
        gh, gw = h // self.patch, w // self.patch
        xn = (x.to(self.device, torch.float32) - self.mean) / self.std
        flat, fgh, fgw = self.processor.patchify(xn, self.patch, self.merge, self.tps)
        if (fgh, fgw) != (gh, gw):
            raise RuntimeError("patchify 网格不符")
        pv = flat.reshape(b * gh * gw, -1).to(self.model_dtype)
        grid_thw = torch.tensor([[1, gh, gw]] * b, dtype=torch.long)
        window_index, _ = get_vision_window_index(
            grid_thw, spatial_merge_size=self.merge, window_size=self.window_size, patch_size=self.patch
        )
        reverse = torch.argsort(window_index).to(self.device)
        self._captured.clear()
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
            self.model(pv, grid_thw=grid_thw.to(self.device))
        unit = self.merge * self.merge
        lh, lw = gh // self.merge, gw // self.merge
        out: dict[str, torch.Tensor] = {}
        for p in self.positions:
            t = self._captured[p].to(torch.float32)
            t = t.reshape(b * gh * gw // unit, unit, self.embed_dim)[reverse]
            t = t.reshape(b, lh, lw, self.merge, self.merge, self.embed_dim)
            out[p] = t.permute(0, 1, 3, 2, 4, 5).reshape(b, gh, gw, self.embed_dim).contiguous()
        self._captured.clear()
        return out


def build(spec: Any, device: str | torch.device = "cuda:0") -> QwenExtractor:
    return QwenExtractor(spec, device)
