"""v2_fair model modules (one file per family, auto-discovered by the registry; modules starting with "_" are not registered).

Families: dinov3 / dinov2 / mae / sam_vith; siglip2 / qwen / sam3 / moge2 / vggt; diffusion / flow / video families.
Each module exports ``SPECS: dict[name -> common.ModelSpec]`` and ``build(spec, device) -> Extractor``.
"""
