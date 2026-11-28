"""协议 v2_fair 的共享原语（计划 fair_rerun_plan_v1.0 §1、§6.2）。

本文件只 import 复用 v1 模块（只读），不修改任何 v1 文件：

* 质量任务的读图与 mask = v1 ``scripts/36._load_image_and_mask`` 的同一组操作（逐行复刻于
  :func:`load_mass_image_and_mask`，其中 letterbox 用 v1 ``data.abo_manifest.letterbox_to_square``，
  mask 缩放用 v1 ``mask_pooling.resize_mask_nearest(mode="nearest-exact")``）。
* 质量池化 = v1 ``mask_pooling.patch_occupancy`` + ``pooled_from_patch_weights``（软占据率加权，所有模型一致）。
* 材质池化 = v1 ``material_pair.backbones._siglip_object_weights`` 的逻辑（硬 0.5 占据；若 0 个硬 patch
  则回退为占据率 > 0 的 patch），做成批量版 :func:`material_object_weights`（逐元素等价）。
* 材质 valid = 硬 0.5 patch 数 >= :data:`MATERIAL_MIN_HARD_TOKENS` (=1)，即 "覆盖 < 1 token 记无效"；
  无效样本如实记 ``valid=False``，向量照常按回退规则池化（不做均值/零填充；全局丢弃集由共享管线决定）。

几何（所有模型、所有任务一致）::

    原图 (H, W) --letterbox_to_square(白 255 / mask 0，居中)--> (S0, S0), S0 = max(H, W)
                --RGB: spec.resize 指定的插值到 (side, side)；mask: nearest-exact 到 (side, side)-->
    x01 [3, side, side] float32 ∈ [0, 1]（模型自己的归一化在 Extractor 内做）

Store 布局（每个 key 一个自包含目录）::

    features/v2_fair/<task>/<model>/<key>/
        features.npz   # 表示向量 [N, C] float32 + 逐行统计（见 REPS_* 与 ROW_STATS）
        index.parquet  # 行顺序 = manifest 顺序（所有模型相同），含 sample_id、valid、n_hard、occ_sum ...
        meta.json      # protocol_version="v2_fair"、几何、精度、候选 key 列表、sample_id 列表 ...
        DONE           # 合并完成标记（存在即视为完成，幂等跳过）
        _parts/p{i:03d}of{n:03d}.npz(.done)   # --part i/n 的分片（合并后删除）

key = position（无噪模型）或 f"{position}_s{sigma:.3f}"（扩散/流模型，σ 网格见 spec）。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from mass_probe.data.abo_manifest import letterbox_to_square
from mass_probe.features.mask_pooling import patch_occupancy, pooled_from_patch_weights, resize_mask_nearest

PROTOCOL_VERSION = "v2_fair"

REPO: Path = Path(__file__).resolve().parents[3]
ROOT: Path = Path(os.environ.get("MASS_PROBE_ROOT", os.environ.get('DATA_ROOT', '.')))
FEATURE_ROOT: Path = REPO / "features" / "v2_fair"
SMOKE_FEATURE_ROOT: Path = REPO / "features" / "v2_fair_smoke"
MS_MODELS: Path = ROOT / "cache" / "hf" / "modelscope" / "models"
HF_HUB: Path = ROOT / "cache" / "hf" / "hub"

TASKS: Tuple[str, ...] = ("mass136", "abo_material", "paco_material")
MATERIAL_TASKS: Tuple[str, ...] = ("abo_material", "paco_material")

TASK_SOURCES: Dict[str, Dict[str, str]] = {
    "mass136": {
        "manifest": "data/manifests/abo_mass136.parquet",
        "data_root": str(ROOT / "data" / "ABO_derived" / "mass136_dataset"),
    },
    "abo_material": {
        "manifest": "data/manifests/material_pair_abo.parquet",
        "data_root": str(ROOT / "data" / "ABO_derived" / "material_pair"),
    },
    "paco_material": {
        "manifest": "data/manifests/material_pair_paco.parquet",
        "data_root": str(ROOT / "data" / "PACO"),
    },
}

MATERIAL_OCCUPANCY_THRESHOLD: float = 0.5
MATERIAL_MIN_HARD_TOKENS: int = 1
REPS_MASS: Tuple[str, ...] = ("target_mask", "cls", "mean")
REPS_MATERIAL: Tuple[str, ...] = ("meanpool", "cls", "mean")
ROW_STATS: Tuple[str, ...] = ("valid", "n_hard", "occ_sum")


def candidate_layers(num_layers: int) -> List[int]:
    """图像编码器候选层（1-based）：{ceil(L/4), ceil(L/2), ceil(3L/4), L}，去重升序。

    例：L=12 → [3, 6, 9, 12]；24 → [6, 12, 18, 24]；32 → [8, 16, 24, 32]；40 → [10, 20, 30, 40]。
    """
    L = int(num_layers)
    if L < 1:
        raise ValueError(f"num_layers must be >= 1, got {L}")
    return sorted({math.ceil(L / 4), math.ceil(L / 2), math.ceil(3 * L / 4), L})


def layer_key(layer_1based: int) -> str:
    """1-based 层号 → v1 报告名（"L06"、"L24"），与 v1 ``layer_report_name`` 一致。"""
    return f"L{int(layer_1based):02d}"


def sigma_tag(sigma: Optional[float]) -> str:
    return "" if sigma is None else f"_s{float(sigma):.3f}"


def key_name(position: str, sigma: Optional[float] = None) -> str:
    """store 子目录名：无噪 → position；有噪 → f"{position}_s{sigma:.3f}"。"""
    return f"{position}{sigma_tag(sigma)}"


@dataclass(frozen=True)
class ModelSpec:
    """一个模型在 v2_fair 下的静态描述（每个 models/<family>.py 导出 ``SPECS: dict[name -> ModelSpec]``）。

    必填（计划 §6.2）：
        name: 模型名（= store 目录名，与 v1 表中行名一致，如 ``dinov3_vitl16``）。
        family: 模型族（= 模块名，如 ``dinov3``）。
        input_side: 质量任务（mass136）letterbox 方形边长。
        positions: 候选位置（图像编码器 = candidate_layers(L) 的 layer_key；扩散 = v1 的 5 个位置）。
        noise_grid: 质量任务 σ 网格；None = 无噪单次前向。
        precision: 精度描述（写进 meta，如 "fp32 weights + bf16 autocast"）。
        weights_dir: 本地权重目录/文件。
        env: conda 环境名。

    可选（默认对无噪图像模型无影响）：
        material_side: 材质任务 letterbox 方形边长；None → input_side。
        noise_grid_material: 材质任务 σ 网格；None → noise_grid。
        noise_k / noise_seeds: 每个 σ>0 的噪声样本数与种子（00_extract 对 K 次 extract 的池化结果取平均；
            σ=None 或 σ=0 时只前向 1 次，seed=None）。
        resize: 方形 letterbox 图 → side 的插值方式（:data:`RESIZERS` 的键，或模块级可 pickle 的函数
            ``f(square_uint8_hwc: np.ndarray, side: int) -> torch.Tensor[3, side, side] float32 ∈ [0,1]``）。
        batch_size / batch_size_material: 默认批大小（图片数；CLI --batch-size 可覆盖）。
        model_dtype / autocast_dtype: 记录用（Extractor 实际按自己的实现）。
        extra: 任意元数据（参数量、hf_id、sha256、v1 来源 ...），原样写进 meta。
    """

    name: str
    family: str
    input_side: int
    positions: Tuple[str, ...]
    noise_grid: Optional[Tuple[float, ...]] = None
    precision: str = "fp32 weights + bf16 autocast"
    weights_dir: str = ""
    env: str = "diffusion_encoder"
    material_side: Optional[int] = None
    noise_grid_material: Optional[Tuple[float, ...]] = None
    noise_k: int = 4
    noise_seeds: Tuple[int, ...] = (1000, 1001, 1002, 1003)
    resize: Union[str, Callable[..., torch.Tensor]] = "tv_bilinear_aa"
    batch_size: int = 32
    batch_size_material: Optional[int] = None
    model_dtype: str = "float32"
    autocast_dtype: Optional[str] = "bfloat16"
    extra: Mapping[str, Any] = field(default_factory=dict)

    def side_for(self, task: str) -> int:
        if task == "mass136":
            return int(self.input_side)
        if task in MATERIAL_TASKS or task.endswith("_material"):
            return int(self.material_side or self.input_side)
        return int(self.input_side)

    def sigmas_for(self, task: str) -> List[Optional[float]]:
        """该任务要遍历的 σ 列表；无噪模型返回 [None]。"""
        grid = self.noise_grid
        if task != "mass136" and self.noise_grid_material is not None:
            grid = self.noise_grid_material
        if grid is None:
            return [None]
        return [float(s) for s in grid]

    def k_for(self, sigma: Optional[float]) -> int:
        if sigma is None or float(sigma) == 0.0:
            return 1
        return int(self.noise_k)

    def seeds_for(self, sigma: Optional[float]) -> List[Optional[int]]:
        if sigma is None or float(sigma) == 0.0:
            return [None]
        seeds = list(self.noise_seeds)[: self.noise_k]
        if len(seeds) != self.noise_k:
            raise ValueError(f"{self.name}: noise_seeds {self.noise_seeds} shorter than noise_k={self.noise_k}")
        return seeds

    def keys_for(self, task: str) -> List[str]:
        """候选 key 列表（positions × σ），写进 meta 的 candidate_keys。"""
        return [key_name(p, s) for s in self.sigmas_for(task) for p in self.positions]

    def batch_for(self, task: str) -> int:
        if task != "mass136" and self.batch_size_material:
            return int(self.batch_size_material)
        return int(self.batch_size)

    def resize_name(self) -> str:
        r = self.resize
        return r if isinstance(r, str) else f"{getattr(r, '__module__', '?')}.{getattr(r, '__qualname__', repr(r))}"

    def to_meta(self) -> Dict[str, Any]:
        d = asdict(self)
        d["resize"] = self.resize_name()
        d["extra"] = dict(self.extra)
        return d


class Extractor:
    """``build(spec, device) -> Extractor`` 的返回对象需要提供：

    * ``extract(x, sigma=None, seed=None) -> Dict[str, torch.Tensor]``
        - ``x``: ``[B, 3, S, S]`` float32 ∈ [0, 1]，已 letterbox 并缩放到 ``spec.side_for(task)``，在 ``device`` 上；
          归一化（ImageNet / 0.5 等）由 Extractor 自己做。
        - 返回 ``{position: token 网格 [B, gh, gw, C]}``，必须包含 ``spec.positions`` 的全部位置（同一次前向，hook 取出）；
          各位置网格可以不同（S 必须能被 gh、gw 整除）；dtype 任意（池化前转 float32）。
        - ``sigma``/``seed``：扩散模型的噪声水平与本次噪声样本种子（00_extract 对 σ>0 调 K 次，seed 取 spec.noise_seeds）。
    * 可选 ``last_globals: Dict[str, torch.Tensor]``：最近一次 ``extract`` 的全局 token ``{position: [B, C]}``（如 CLS），
      存为 rep ``cls``；没有该属性/为空的模型不存 ``cls``。
    * 可选 ``describe() -> dict``：写进 meta 的 backbone 描述。
    """

    def extract(self, x: torch.Tensor, sigma: Optional[float] = None, seed: Optional[int] = None) -> Dict[str, torch.Tensor]:
        raise NotImplementedError


def _resize_tv_bilinear_aa(square: np.ndarray, side: int) -> torch.Tensor:
    """v1 ``build_rgb_transform((side, side))`` 的同一组操作（uint8 上 bilinear+antialias，再 /255）。

    即 DINOv3 / MAE / VGGT（v1 scripts/36、44_extra、66）的 RGB 路径（不含归一化）。
    """
    from mass_probe.features.transforms import build_rgb_transform

    tf = _TV_CACHE.get(("bilinear", side))
    if tf is None:
        tf = build_rgb_transform((side, side), mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0), antialias=True)
        _TV_CACHE[("bilinear", side)] = tf
    return tf(square)


def _resize_tv_bicubic_aa(square: np.ndarray, side: int) -> torch.Tensor:
    """v1 SigLIP ``_siglip_transform``：uint8 上 bicubic+antialias，再 /255（不含归一化）。"""
    from torchvision.transforms import v2

    tf = _TV_CACHE.get(("bicubic", side))
    if tf is None:
        tf = v2.Compose(
            [
                v2.ToImage(),
                v2.Resize((side, side), interpolation=v2.InterpolationMode.BICUBIC, antialias=True),
                v2.ToDtype(torch.float32, scale=True),
            ]
        )
        _TV_CACHE[("bicubic", side)] = tf
    return tf(square)


def _resize_pil_bicubic(square: np.ndarray, side: int) -> torch.Tensor:
    """v1 DINOv2 / MoGe2 / Qwen（scripts/53、44_qwen）：PIL BICUBIC 到 side，再 /255。"""
    from PIL import Image

    pil = Image.fromarray(square).resize((side, side), Image.BICUBIC)
    return torch.from_numpy(np.asarray(pil, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()


def _resize_pil_bilinear(square: np.ndarray, side: int) -> torch.Tensor:
    """PIL BILINEAR 到 side，再 /255（HF 图像处理器 resample=2 的常见默认）。"""
    from PIL import Image

    pil = Image.fromarray(square).resize((side, side), Image.BILINEAR)
    return torch.from_numpy(np.asarray(pil, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()


_TV_CACHE: Dict[Tuple[str, int], Any] = {}

RESIZERS: Dict[str, Callable[[np.ndarray, int], torch.Tensor]] = {
    "tv_bilinear_aa": _resize_tv_bilinear_aa,
    "tv_bicubic_aa": _resize_tv_bicubic_aa,
    "pil_bicubic": _resize_pil_bicubic,
    "pil_bilinear": _resize_pil_bilinear,
}


def get_resizer(resize: Union[str, Callable[..., torch.Tensor]]) -> Callable[[np.ndarray, int], torch.Tensor]:
    if callable(resize):
        return resize
    if resize not in RESIZERS:
        raise KeyError(f"unknown resize mode {resize!r}; known: {sorted(RESIZERS)}")
    return RESIZERS[resize]


def read_rgb_uint8(path: Union[str, Path]) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def read_mask_binary(path: Union[str, Path], expect_hw: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """mask PNG → float32 {0,1}（> 127 为前景，与 v1 相同）；尺寸与原图不符时抛 ValueError（v1 同样记 load error）。"""
    from PIL import Image

    mask = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    if expect_hw is not None and tuple(mask.shape[:2]) != tuple(expect_hw):
        raise ValueError(f"{path}: mask {mask.shape} != image {tuple(expect_hw)}")
    return (mask > 127).astype(np.float32)


def letterbox_rgb(rgb: np.ndarray, side: int, resize: Union[str, Callable[..., torch.Tensor]] = "tv_bilinear_aa", fill: int = 255) -> torch.Tensor:
    """原图 uint8 [H, W, 3] → 居中白底方形 → resize 到 side → float32 [3, side, side] ∈ [0, 1]。"""
    sq = letterbox_to_square(rgb, fill=fill)
    return get_resizer(resize)(sq, int(side))


def letterbox_mask(mask01: np.ndarray, side: int) -> torch.Tensor:
    """mask float32 {0,1} [H, W] → 居中 0 填充方形 → nearest-exact 到 side → float32 [1, side, side]。"""
    sq = letterbox_to_square(np.asarray(mask01, dtype=np.float32), fill=0.0)
    return resize_mask_nearest(torch.from_numpy(sq)[None, None], (int(side), int(side)), mode="nearest-exact")[0]


def letterbox(
    img: np.ndarray,
    mask: Optional[np.ndarray],
    side: int,
    fill: int = 255,
    resize: Union[str, Callable[..., torch.Tensor]] = "tv_bilinear_aa",
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """§6.2 的 ``letterbox(img, mask, side, fill=白) → 张量``：返回 (x01 [3,S,S], mask [1,S,S] or None)。

    ``mask`` 可以是 uint8 原始 mask（> 127 前景）或已二值化的 float {0,1}。
    """
    if mask is not None and tuple(mask.shape[:2]) != tuple(img.shape[:2]):
        raise ValueError(f"mask {mask.shape} != image {img.shape[:2]}")
    x = letterbox_rgb(img, side, resize=resize, fill=fill)
    m = None
    if mask is not None:
        m01 = (mask > 127).astype(np.float32) if mask.dtype == np.uint8 else (np.asarray(mask) > 0.5).astype(np.float32)
        m = letterbox_mask(m01, side)
    return x, m


def load_mass_image_and_mask(
    rgb_path: Union[str, Path], mask_path: Union[str, Path], side: int, resize: Union[str, Callable[..., torch.Tensor]] = "tv_bilinear_aa"
) -> Tuple[torch.Tensor, torch.Tensor]:
    """v1 ``scripts/36._load_image_and_mask`` 的逐行复刻（不含归一化）：返回 (x01 [3,S,S], mask [1,S,S])。

    v1 原文：rgb uint8 → letterbox_to_square(fill=255)；mask (>127).float32 → letterbox_to_square(fill=0)；
    rgb_transform(rgb_sq)（= build_rgb_transform((S,S), mean, std) 的 resize 部分）；
    resize_mask_nearest(mask_sq[None,None], (S,S), "nearest-exact")[0]。
    """
    rgb = read_rgb_uint8(rgb_path)
    from PIL import Image

    mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
    if mask.shape != rgb.shape[:2]:
        raise ValueError(f"{mask_path}: mask {mask.shape} != image {rgb.shape[:2]}")
    rgb_sq = letterbox_to_square(rgb, fill=255)
    mask_sq = letterbox_to_square((mask > 127).astype(np.float32), fill=0.0)
    x01 = get_resizer(resize)(rgb_sq, int(side))
    mask_t = resize_mask_nearest(torch.from_numpy(mask_sq)[None, None], (int(side), int(side)), mode="nearest-exact")[0]
    return x01, mask_t


def grid_to_tokens(grid: torch.Tensor) -> torch.Tensor:
    """[B, gh, gw, C] → [B, gh*gw, C]（行优先，与 v1 patch 顺序一致）。"""
    if grid.dim() != 4:
        raise ValueError(f"token grid must be [B, gh, gw, C], got {tuple(grid.shape)}")
    b, gh, gw, c = grid.shape
    return grid.reshape(b, gh * gw, c)


def mass_soft_pool(grid: torch.Tensor, masks: torch.Tensor) -> Dict[str, torch.Tensor]:
    """质量：v1 软占据率加权（patch_occupancy + pooled_from_patch_weights），所有模型一致。

    Args:
        grid: [B, gh, gw, C] token 网格（任意 dtype；转 float32）。
        masks: [B, 1, S, S] {0,1} mask（与 x 同几何）。
    Returns:
        {"target_mask": [B,C], "mean": [B,C], "occ_sum": [B], "n_hard": [B]}（float32 / int32）。
    """
    tokens = grid_to_tokens(grid).to(torch.float32)
    gh, gw = int(grid.shape[1]), int(grid.shape[2])
    w = patch_occupancy(masks.to(tokens.device, torch.float32), (gh, gw)).flatten(1)
    pooled, eff = pooled_from_patch_weights(tokens, w)
    return {
        "target_mask": pooled,
        "mean": tokens.mean(dim=1),
        "occ_sum": eff,
        "n_hard": (w >= MATERIAL_OCCUPANCY_THRESHOLD).sum(dim=1).to(torch.int32),
    }


def material_object_weights(masks: torch.Tensor, grid_hw: Tuple[int, int], threshold: float = MATERIAL_OCCUPANCY_THRESHOLD) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """v1 ``_siglip_object_weights`` 的批量版（逐元素等价）。

    Args:
        masks: [M, 1, S, S] {0,1}。
        grid_hw: (gh, gw)。
    Returns:
        (w [M, N] float32 ∈ {0,1}, n_hard [M] int32, occ_sum [M] float32)；
        w = (occ >= threshold)；若某行 n_hard == 0 则该行 w = (occ > 0)（回退，v1 同）。
    """
    occ = patch_occupancy(masks.to(torch.float32), grid_hw).flatten(1)
    hard = (occ >= threshold).to(torch.float32)
    n_hard = hard.sum(dim=1)
    any_ = (occ > 0).to(torch.float32)
    w = torch.where((n_hard == 0).unsqueeze(1), any_, hard)
    return w, n_hard.to(torch.int32), occ.sum(dim=1)


def material_pool_image(tokens: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """一张图的 tokens [N, C] 与其 m 个实例的权重 [m, N] → [m, C]（= v1 pooled_from_patch_weights 的数学）。"""
    tokens = tokens.to(torch.float32)
    w = w.to(tokens.device, torch.float32)
    eff = w.sum(dim=1).clamp_min(1e-6).unsqueeze(1)
    return (w @ tokens) / eff


def material_valid(n_hard: Union[np.ndarray, torch.Tensor], min_tokens: int = MATERIAL_MIN_HARD_TOKENS):
    """材质 valid：硬 0.5 patch 数 >= min_tokens（默认 1）。"""
    return n_hard >= min_tokens


@dataclass
class TaskTable:
    """一个任务的样本表（行顺序 = manifest 顺序，所有模型相同）。

    Attributes:
        task: 任务名。
        df: pandas DataFrame（含 ``sample_id``、``rgb_abspath``、``mask_abspath``、``image_key``）。
        groups: 按图分组的行号列表（first-seen 顺序）；质量任务每行一组。
    """

    task: str
    df: Any
    groups: List[List[int]]

    @property
    def sample_ids(self) -> List[str]:
        return [str(s) for s in self.df["sample_id"].tolist()]

    def part_groups(self, part: int, n_parts: int, batch: int = 1) -> List[List[int]]:
        """--part i/n：按图组连续切分，返回本分片的组。

        切分边界对齐到 ``batch`` 的整数倍（先按 batch 切成批，再把批均分给各分片），因此在批大小相同时，
        每个前向批的组成与分片数无关（bf16 autocast 下前向结果依赖批组成，见 interface_requests）。
        """
        if not (0 <= part < n_parts):
            raise ValueError(f"part {part} not in [0, {n_parts})")
        ng = len(self.groups)
        b = max(1, int(batch))
        nb = (ng + b - 1) // b
        lo = ((nb * part) // n_parts) * b
        hi = min(ng, ((nb * (part + 1)) // n_parts) * b)
        return self.groups[lo:hi]


def load_task_table(task: str, limit: int = 0) -> TaskTable:
    """读 manifest，构造样本表。

    * mass136：abo_mass136.parquet 的 valid 行，按 row_id 稳定排序（= v1 scripts/36）；sample_id 用 manifest 列。
    * abo_material：material_pair_abo.parquet 原顺序；sample_id = image_id；rgb/mask = <root>/<image_id>/{orig.jpg,mask.png}
      （= v1 resolve_instance_paths("abo")）。
    * paco_material：material_pair_paco.parquet 原顺序；sample_id = f"{image_id}_{ann_id}"；rgb/mask = manifest 的
      image_path/mask_path（经 v1 remap_legacy_path 映射到本机，= v1 manifest_columns_resolver）。
    ``limit > 0``：质量取前 limit 行；材质取前 limit 个实例（按整图截断，至少 limit 行所在的图全保留后再截到 limit 行）。
    """
    import pandas as pd

    from mass_probe.paths import remap_legacy_path

    src = TASK_SOURCES[task]
    man = pd.read_parquet(REPO / src["manifest"])
    root = Path(src["data_root"])
    if task == "mass136":
        df = man[man["valid"]].sort_values("row_id", kind="stable").reset_index(drop=True)
        df["rgb_abspath"] = [str(root / str(p)) for p in df["rgb_path"]]
        df["mask_abspath"] = [str(root / str(p)) for p in df["mask_path"]]
        df["image_key"] = df["sample_id"].astype(str)
    elif task == "abo_material":
        df = man.reset_index(drop=True).copy()
        df["sample_id"] = df["image_id"].astype(str)
        df["rgb_abspath"] = [str(root / str(i) / "orig.jpg") for i in df["image_id"]]
        df["mask_abspath"] = [str(root / str(i) / "mask.png") for i in df["image_id"]]
        df["image_key"] = df["image_id"].astype(str)
    elif task == "paco_material":
        df = man.reset_index(drop=True).copy()
        df["sample_id"] = [f"{int(i)}_{int(a)}" for i, a in zip(df["image_id"], df["ann_id"])]
        df["rgb_abspath"] = [remap_legacy_path(str(p)) for p in df["image_path"]]
        df["mask_abspath"] = [remap_legacy_path(str(p)) for p in df["mask_path"]]
        df["image_key"] = df["image_id"].astype(str)
    else:
        raise ValueError(f"unknown task {task!r}; known {TASKS}")
    if not df["sample_id"].is_unique:
        raise RuntimeError(f"{task}: sample_id not unique")
    if limit and limit > 0:
        df = df.iloc[: int(limit)].reset_index(drop=True)
    groups: Dict[str, List[int]] = {}
    for i, k in enumerate(df["image_key"].tolist()):
        groups.setdefault(k, []).append(i)
    return TaskTable(task=task, df=df, groups=list(groups.values()))


class GroupDataset(torch.utils.data.Dataset):
    """一项 = 一张图及其所有实例 mask（质量任务一张图一个 mask）。"""

    def __init__(self, table: TaskTable, groups: List[List[int]], side: int, resize: Union[str, Callable[..., torch.Tensor]]):
        self.groups = groups
        self.side = int(side)
        self.resize = resize
        self.rgb = table.df["rgb_abspath"].tolist()
        self.mask = table.df["mask_abspath"].tolist()
        self.task = table.task

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, gi: int) -> Dict[str, Any]:
        rows = self.groups[gi]
        out: Dict[str, Any] = {"rows": rows, "x": None, "masks": None, "ok": [], "errors": []}
        try:
            if self.task == "mass136":
                r = rows[0]
                x, m = load_mass_image_and_mask(self.rgb[r], self.mask[r], self.side, self.resize)
                out.update(x=x, masks=m[None], ok=[True])
                return out
            rgb = read_rgb_uint8(self.rgb[rows[0]])
            x = letterbox_rgb(rgb, self.side, resize=self.resize)
        except Exception as exc:
            out["errors"] = [{"row": int(r), "stage": "rgb_load", "error": repr(exc)} for r in rows]
            out["ok"] = [False] * len(rows)
            return out
        masks = []
        for r in rows:
            try:
                m01 = read_mask_binary(self.mask[r], expect_hw=rgb.shape[:2])
                masks.append(letterbox_mask(m01, self.side))
                out["ok"].append(True)
            except Exception as exc:
                masks.append(torch.zeros(1, self.side, self.side, dtype=torch.float32))
                out["ok"].append(False)
                out["errors"].append({"row": int(r), "stage": "mask_load", "error": repr(exc)})
        out.update(x=x, masks=torch.stack(masks))
        return out


def collate_groups(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return items


def store_dir(out_root: Union[str, Path], task: str, model: str, key: str) -> Path:
    return Path(out_root) / task / model / key


def part_name(part: int, n_parts: int) -> str:
    return f"p{int(part):03d}of{int(n_parts):03d}"


def part_path(out_root: Union[str, Path], task: str, model: str, key: str, part: int, n_parts: int) -> Path:
    return store_dir(out_root, task, model, key) / "_parts" / f"{part_name(part, n_parts)}.npz"


def is_done(path: Path) -> bool:
    return Path(str(path) + ".done").exists() if path.suffix == ".npz" else (path / "DONE").exists()


def key_done(out_root: Union[str, Path], task: str, model: str, key: str) -> bool:
    return (store_dir(out_root, task, model, key) / "DONE").exists()


def atomic_savez(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_part(path: Path, arrays: Mapping[str, np.ndarray], info: Mapping[str, Any]) -> None:
    """写一个 (key, part) 分片并打 done 标记（npz 先写临时文件再 rename；最后写 .done）。"""
    atomic_savez(path, arrays)
    atomic_write_text(Path(str(path) + ".done"), json.dumps(dict(info), sort_keys=True, default=str))


def sha256_strings(items: Iterable[str]) -> str:
    h = hashlib.sha256()
    for s in items:
        h.update(str(s).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def file_sha256(path: Union[str, Path], chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class _Lock:
    """O_EXCL 文件锁（合并时防并发）；超时 stale（> 2 h）自动清理。"""

    def __init__(self, path: Path):
        self.path = path
        self.fd: Optional[int] = None

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(self.fd, f"{os.getpid()} {time.time()}".encode())
            return True
        except FileExistsError:
            try:
                if time.time() - self.path.stat().st_mtime > 7200:
                    self.path.unlink()
                    return self.acquire()
            except FileNotFoundError:
                return self.acquire()
            return False

    def release(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass


def merge_parts(
    out_root: Union[str, Path],
    task: str,
    model: str,
    key: str,
    n_parts: int,
    table: TaskTable,
    meta: Mapping[str, Any],
    keep_parts: bool = False,
) -> Optional[Dict[str, Any]]:
    """若 key 的 n 个分片都已 done，则按分片顺序合并为 features.npz + index.parquet + meta.json + DONE。

    返回写出的 meta；分片不全或别的进程正在合并时返回 None。合并时核对行号覆盖全部样本且顺序与 table 一致。
    """
    d = store_dir(out_root, task, model, key)
    if (d / "DONE").exists():
        return None
    parts = [part_path(out_root, task, model, key, i, n_parts) for i in range(n_parts)]
    if not all(Path(str(p) + ".done").exists() for p in parts):
        return None
    others = [p for p in (d / "_parts").glob("p*of*.npz") if p not in parts and not p.name.endswith(f"of{n_parts:03d}.npz")]
    if others:
        raise RuntimeError(f"{d}: found shards with a different n_parts: {[o.name for o in others][:4]}")
    lock = _Lock(d / ".merge.lock")
    if not lock.acquire():
        return None
    try:
        if (d / "DONE").exists():
            return None
        loaded = [dict(np.load(p, allow_pickle=False)) for p in parts]
        rows = np.concatenate([x["rows"] for x in loaded])
        n = len(table.df)
        if rows.shape[0] != n or not np.array_equal(rows, np.arange(n)):
            raise RuntimeError(f"{d}: merged rows do not cover 0..{n - 1} in order (got {rows.shape[0]} rows)")
        names = sorted({k for x in loaded for k in x.keys() if k != "rows"})
        arrays = {}
        for k in names:
            ref = next(x[k] for x in loaded if k in x)
            blocks = []
            for x in loaded:
                if k in x:
                    blocks.append(x[k])
                elif len(x["rows"]) == 0:
                    blocks.append(np.zeros((0,) + ref.shape[1:], dtype=ref.dtype))
                else:
                    raise RuntimeError(f"{d}: shard with {len(x['rows'])} rows lacks array {k!r}")
            arrays[k] = np.concatenate(blocks)
        arrays["sample_id"] = np.asarray(table.sample_ids)
        n_nan = int(sum(int(np.isnan(v).sum()) for v in arrays.values() if np.issubdtype(v.dtype, np.floating)))
        n_inf = int(sum(int(np.isinf(v).sum()) for v in arrays.values() if np.issubdtype(v.dtype, np.floating)))
        atomic_savez(d / "features.npz", arrays)

        idx = _index_frame(table)
        for s in ROW_STATS:
            if s in arrays:
                idx[s] = arrays[s]
        idx.to_parquet(d / "index.parquet", index=False)

        reps = {k: list(arrays[k].shape[1:]) for k in names if arrays[k].ndim == 2}
        full_meta = dict(meta)
        full_meta.update(
            {
                "protocol_version": PROTOCOL_VERSION,
                "task": task,
                "model": model,
                "key": key,
                "n_rows": int(n),
                "n_valid": int(arrays["valid"].sum()) if "valid" in arrays else None,
                "n_nan": n_nan,
                "n_inf": n_inf,
                "reps": reps,
                "npz_keys": sorted(arrays.keys()),
                "n_parts": int(n_parts),
                "sample_ids_sha256": sha256_strings(table.sample_ids),
                "sample_ids": table.sample_ids,
                "merged_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
        )
        part_infos = []
        for p in parts:
            try:
                part_infos.append(json.loads(Path(str(p) + ".done").read_text()))
            except Exception:
                part_infos.append({})
        full_meta["parts"] = part_infos
        errs = [e for pi in part_infos for e in pi.get("load_errors", [])]
        full_meta["n_load_errors"] = len(errs)
        full_meta["load_errors"] = errs
        atomic_write_text(d / "meta.json", json.dumps(full_meta, indent=1, sort_keys=True, default=str))
        atomic_write_text(d / "DONE", time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
        if not keep_parts:
            for p in parts:
                for q in (p, Path(str(p) + ".done")):
                    try:
                        q.unlink()
                    except FileNotFoundError:
                        pass
            try:
                (d / "_parts").rmdir()
            except OSError:
                pass
        return full_meta
    finally:
        lock.release()


_INDEX_COLS: Dict[str, Tuple[str, ...]] = {
    "mass136": (
        "row_id", "sample_id", "image_id", "group_key", "split", "product_type", "num_instances",
        "target_log2_mass", "effective_patch_area",
    ),
    "abo_material": (
        "sample_id", "image_id", "item_id", "product_type", "material", "material_raw", "mask_source",
        "split_s1", "fold_s2",
    ),
    "paco_material": (
        "sample_id", "image_id", "ann_id", "is_part", "obj_ann_id", "parent_ann_id", "lvis_category", "category_id",
        "material", "material_raw", "paco_split", "split_s1", "fold_s2",
    ),
}


def _index_frame(table: TaskTable):
    import pandas as pd

    cols = [c for c in _INDEX_COLS.get(table.task, ("sample_id",)) if c in table.df.columns]
    idx = table.df[cols].copy().reset_index(drop=True)
    idx.insert(0, "feature_row", np.arange(len(idx), dtype=np.int64))
    return idx


def load_store(out_root: Union[str, Path], task: str, model: str, key: str) -> Tuple[Dict[str, np.ndarray], Any, Dict[str, Any]]:
    """读一个已完成的 key store：(arrays, index DataFrame, meta)。供共享管线 / 冒烟 / 回归用。"""
    import pandas as pd

    d = store_dir(out_root, task, model, key)
    if not (d / "DONE").exists():
        raise FileNotFoundError(f"store not done: {d}")
    arrays = dict(np.load(d / "features.npz", allow_pickle=False))
    idx = pd.read_parquet(d / "index.parquet")
    meta = json.loads((d / "meta.json").read_text())
    return arrays, idx, meta


def geometry_meta(spec: ModelSpec, task: str) -> Dict[str, Any]:
    side = spec.side_for(task)
    return {
        "input_side": side,
        "letterbox": "centred square (S0=max(H,W)); RGB fill 255 (white), mask fill 0; whole image, aspect preserved",
        "rgb_resize": spec.resize_name(),
        "mask_resize": "nearest-exact (v1 resize_mask_nearest) after letterbox; mask = (png > 127)",
        "mass_loader": "v1 scripts/36._load_image_and_mask ops (common.load_mass_image_and_mask)" if task == "mass136" else None,
        "pooling": (
            "soft occupancy: patch_occupancy (area average) + pooled_from_patch_weights (v1 mask_pooling)"
            if task == "mass136"
            else "hard occupancy >= 0.5, fallback occupancy > 0 when no hard patch (v1 _siglip_object_weights), mean of tokens"
        ),
        "valid_rule": (
            "mass136: manifest valid (all rows); n_hard/occ_sum recorded"
            if task == "mass136"
            else f"n_hard(occ>=0.5) >= {MATERIAL_MIN_HARD_TOKENS}; invalid rows keep their fallback-pooled vector (no fill)"
        ),
    }
