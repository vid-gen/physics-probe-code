# venc: frozen video-encoder adapter layer

Shared wrappers used by the Physion++ feature extraction (and by other video feature extractors of this area):
V-JEPA 2 (HF `VJEPA2Model`), V-JEPA 2.1 (official repo `app/vjepa_2_1`, set `VJEPA2_REPO`), VideoMAEv2 (official
`models/modeling_finetune.py`, set `VIDEOMAEV2_REPO`), VideoPrism (official JAX package) and the Qwen3-VL vision tower
(before the merger). `registry.py` lists every checkpoint with its official source and revision; weights are read from
`$MODEL_ROOT/venc_weights/<ckpt_id>`. See `MODEL_SOURCES.md` and `model_loading/` for revisions and loading checks.
Third-party repositories are not shipped. Import with `code/events_physion_depth` on `sys.path` (`from venc import load_encoder`).
The `READY/` smoke-test markers of the original tree are not included (`ready()` then returns False; it is not used by the extractors).
