"""v2_fair 模型模块（每族一个文件，registry 自动发现；以 "_" 开头的模块不注册）。

模型族：dinov3 / dinov2 / mae / sam_vith；siglip2 / qwen / sam3 / moge2 / vggt；扩散/流/视频各族。
每个模块导出 ``SPECS: dict[name -> common.ModelSpec]`` 与 ``build(spec, device) -> Extractor``。
"""
