"""fair_rerun 统一管线（协议 v2_fair）。

计划：$ROOT/diffusion_encoder/plans/fair_rerun_plan_v1.0.txt（§1 协议、§6 文件布局与接口）。

* :mod:`.common`   -- 几何（letterbox）、池化（质量软占据率 / 材质硬 0.5+回退）、valid 判定、候选层规则、store 读写与 done 标记。
                       
* :mod:`.registry` -- 自动发现 :mod:`.models` 下各模型模块的 ``SPECS`` 与 ``build``。
* :mod:`.models`   -- 每个模型族一个文件（dinov3/dinov2/mae/sam_vith 及其他各族）。
* :mod:`.spins`    -- R-2 spins 对齐。

入口脚本：scripts/v2_fair/00_extract.py。
"""

PROTOCOL_VERSION = "v2_fair"
