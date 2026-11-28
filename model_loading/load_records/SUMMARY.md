# Load-check records

| model_key | area | status | device | env | n_params | key check | outputs (name: shape) | seconds |
|---|---|---|---|---|---|---|---|---|
| dinov3_vits16 | image_geometry | ok | cpu | diffusion_encoder | 21596544 | missing 0 / unexpected 0 | L06_cls: [1, 384]; L06_patch_tokens: [1, 16, 16, 384]; L12_cls: [1, 384]; L12_patch_tokens: [1, 16, 16, 384] | 41.4 |
| dinov3_vitb16 | image_geometry | ok | cpu | diffusion_encoder | 85660416 | missing 0 / unexpected 0 | L06_cls: [1, 768]; L06_patch_tokens: [1, 16, 16, 768]; L12_cls: [1, 768]; L12_patch_tokens: [1, 16, 16, 768] | 1.9 |
| dinov3_vitl16 | image_geometry | ok | cpu | diffusion_encoder | 303129600 | missing 0 / unexpected 0 | L12_cls: [1, 1024]; L12_patch_tokens: [1, 16, 16, 1024]; L24_cls: [1, 1024]; L24_patch_tokens: [1, 16, 16, 1024] | 5.2 |
| dinov3_vith16plus | image_geometry | ok | cpu | diffusion_encoder | 840592640 | missing 0 / unexpected 0 | L16_cls: [1, 1280]; L16_patch_tokens: [1, 16, 16, 1280]; L32_cls: [1, 1280]; L32_patch_tokens: [1, 16, 16, 1280] | 19.3 |
| dinov3_vit7b16 | image_geometry | ok | cpu | diffusion_encoder | 6716035072 | missing 0 / unexpected 0 | L20_cls: [1, 4096]; L20_patch_tokens: [1, 16, 16, 4096]; L40_cls: [1, 4096]; L40_patch_tokens: [1, 16, 16, 4096] | 118.2 |
| mae_vitl16 | image_geometry | ok | cpu | diffusion_encoder | 303301632 | missing 0 / unexpected 0 | L12_patch_tokens: [1, 16, 16, 1024]; L24_patch_tokens: [1, 16, 16, 1024] | 8.5 |
| siglip2_base_512 | image_geometry | ok | cpu | diffusion_encoder | 93520128 | missing 0 / unexpected 0 | L06_patch_tokens: [1, 32, 32, 768]; L12_patch_tokens: [1, 32, 32, 768]; pooler_output: [1, 768] | 5.6 |
| sam3 | image_geometry | ok | cpu | diffusion_encoder | 454038784 | missing 0 / unexpected 0 | L16_tokens: [1, 72, 72, 1024]; L32_tokens: [1, 72, 72, 1024] | 23.1 |
| moge2_vitl | image_geometry | ok | cpu | diffusion_encoder | 326209221 | missing 0 / unexpected 0 | L12_patch_tokens: [1, 18, 18, 1024]; L24_patch_tokens: [1, 18, 18, 1024] | 12.8 |
| vggt_1b | image_geometry | ok | cpu | diffusion_encoder | 909112320 | missing 0 / unexpected 0 | L12_frame_global_concat: [1, 37, 37, 2048]; L24_frame_global_concat: [1, 37, 37, 2048]; enc_patch_tokens: [1, 37, 37, 1024] | 26.1 |
| video_depth_anything_vitb | image_geometry | ok | cpu | diffusion_encoder | 114441409 | missing 0 / unexpected 0 | native_relative_depth: [1, 1, 504, 504]; post_motion0_layer3_rn: [1, 128, 36, 36]; post_motion3_path3: [1, 128, 72, 72] | 9.3 |
| vjepa2_vitl_256 | video | ok | cpu | vjepa_probe | 325971328 | missing 0 / unexpected 0 | block_00: [1, 576, 1024]; block_12: [1, 576, 1024]; block_23: [1, 576, 1024] | 50.9 |
| vjepa2_vitg_256 | video | ok | cpu | vjepa_probe | 1034555264 | missing 0 / unexpected 0 | block_00: [1, 576, 1408]; block_20: [1, 576, 1408]; block_39: [1, 576, 1408] | 18.6 |
| vjepa21_vitb | video | ok | cpu | vjepa_probe | 86833152 | missing 0 / unexpected 0 | block_00: [1, 576, 768]; block_06: [1, 576, 768]; block_11: [1, 576, 768]; encoder_output: [1, 576, 768] | 5.3 |
| vjepa21_vitl | video | ok | cpu | vjepa_probe | 304680960 | missing 0 / unexpected 0 | block_00: [1, 576, 1024]; block_12: [1, 576, 1024]; block_23: [1, 576, 1024]; encoder_output: [1, 576, 1024] | 9.4 |
| vjepa21_vitg | video | ok | cpu | vjepa_probe | 1013267968 | missing 0 / unexpected 0 | block_00: [1, 576, 1408]; block_20: [1, 576, 1408]; block_39: [1, 576, 1408]; encoder_output: [1, 576, 1408] | 19.8 |
| vjepa21_vitG | video | ok | cpu | vjepa_probe | 1845216768 | missing 0 / unexpected 0 | block_00: [1, 576, 1664]; block_24: [1, 576, 1664]; block_47: [1, 576, 1664]; encoder_output: [1, 576, 1664] | 23.6 |
| videomaev2_g | video | ok | cpu | vjepa_probe | 1012611142 | missing 0 / unexpected 0 | block_00: [1, 2048, 1408]; block_20: [1, 2048, 1408]; block_39: [1, 2048, 1408]; forward_features: [1, 1408] | 20.0 |
| videoprism_l | video | ok | cpu | videoprism_jax | 353965056 | missing 0 / unexpected 0 | final_embeddings: [1, 484, 1024] | 44.8 |
| qwen3vl_8b_vis | video | ok | cpu | vjepa_probe | 576388336 | missing 0 / unexpected 0 | block_00: [576, 1152]; block_13: [576, 1152]; block_26: [576, 1152] | 15.3 |
| flux_schnell | generative | ok | cpu | v2f_diffusion | {'clip_l': 123060480, 't5_xxl': 4762310656, 'transformer': 11891178560, 'vae': 83819683} | missing 0 / unexpected 0 | D19: [1, 3072, 16, 16]; D7: [1, 3072, 16, 16]; S38: [1, 3072, 16, 16] | 200.3 |
| minimax_h3 | generative | ok | cpu | v2f_diffusion | {'transformer': 33122992896, 'vae_encoder_kept': 180338488, 'vae_total': 2603868984} | missing 0 / unexpected 0 | L10: [1, 5376, 1, 8, 8]; L40: [1, 5376, 1, 8, 8]; L50: [1, 5376, 1, 8, 8] | 190.0 |
| ltx25_22b | generative | ok | cpu | ltx25_probe | {'transformer_video_stream': 13123337344, 'vae_encoder': 318936897} | missing 0 / unexpected 0 | L10: [1, 4096, 1, 8, 8]; L29: [1, 4096, 1, 8, 8]; L48: [1, 4096, 1, 8, 8] | 49.9 |
| wow_1p3b | generative | ok | cpu | wow_probe | {'transformer': 1419119680, 'umt5': 5680910336, 'vae': 126892531} | missing 0 / unexpected 0 | L12: [1, 1536, 16, 16]; L30: [1, 1536, 16, 16]; L6: [1, 1536, 16, 16] | 248.9 |
| cosmos25_2b | generative | ok | cpu | cosmos_probe | {'transformer': 2059174912, 'vae': 126892531} | missing 0 / unexpected 0 | L14: [1, 2048, 16, 16]; L28: [1, 2048, 16, 16]; L4: [1, 2048, 16, 16] | 60.5 |
| beats_iter3_plus_as2m | audio | ok | cpu | audio_enc | 90311792 | missing 0 / unexpected 0 | layer12_mean: [1, 768]; layer12_onset: [1, 768]; layer4_mean: [1, 768]; layer4_onset: [1, 768] | 4.5 |
| beats_random_init | audio | ok | cpu | audio_enc | 90311792 | missing 0 / unexpected 0 | layer12_mean: [1, 768]; layer12_onset: [1, 768]; layer4_mean: [1, 768]; layer4_onset: [1, 768] | 4.9 |
| audiomae_vitb16_as2m | audio | ok | cpu | audio_enc | 85648128 | missing 0 / unexpected 0 | layer12_mean: [1, 768]; layer12_onset: [1, 768]; layer4_mean: [1, 768]; layer4_onset: [1, 768] | 17.6 |
| ast_audioset_10_10_0_4593 | audio | ok | cpu | audio_enc | 86187264 | missing 0 / unexpected 0 | layer12_mean: [1, 768]; layer12_onset: [1, 768]; layer4_mean: [1, 768]; layer4_onset: [1, 768] | 28.4 |
| whisper_large_v3_encoder | audio | ok | cpu | audio_enc | 636968960 | missing 0 / unexpected 0 | layer16_mean: [1, 1280]; layer16_onset: [1, 1280]; layer24_mean: [1, 1280]; layer24_onset: [1, 1280] | 48.3 |
| qwen2_5_omni_7b_audio_encoder | audio | ok | cpu | audio_enc | 639647232 | missing 0 / unexpected 0 | layer16_mean: [1, 1280]; layer16_onset: [1, 1280]; layer24_mean: [1, 1280]; layer24_onset: [1, 1280] | 11.4 |
| sparsh_dino_vits | tactile | ok | cpu | touch_probe | 21894144 | missing 0 / unexpected 0 | patch_mean_final: [1, 384]; register_final: [1, 384] | 56.7 |
| sparsh_dino_vitb | tactile | ok | cpu | touch_probe | 86255616 | missing 0 / unexpected 0 | patch_mean_final: [1, 768]; register_final: [1, 768] | 2.2 |
| sparsh_dinov2_vitb | tactile | ok | cpu | touch_probe | 86256384 | missing 0 / unexpected 0 | patch_mean_final: [1, 768]; register_final: [1, 768] | 2.4 |
| sparsh_mae_vitb | tactile | ok | cpu | touch_probe | 86254848 | missing 0 / unexpected 0 | patch_mean_final: [1, 768] | 2.7 |
| sparsh_ijepa_vitb | tactile | ok | cpu | touch_probe | 86255616 | missing 0 / unexpected 0 | patch_mean_final: [1, 768]; register_final: [1, 768] | 2.3 |
| sparsh_vjepa_vitb | tactile | ok | cpu | touch_probe | 86255616 | missing 0 / unexpected 0 | n_tokens: [1, 600, 768]; patch_mean_final: [1, 768] | 2.1 |
| tvl_vitb | tactile | ok | cpu | touch_tvl | 86389248 | missing 0 / unexpected 0 | cls_final: [1, 768]; head: [1, 768]; patch_mean_final: [1, 768] | 15.3 |
| unitouch_vitl14 | tactile | ok | cpu | touch_anytouch | 304877568 | missing 0 / unexpected 0 | head_embedding: [1, 1024]; patch_mean_final: [1, 1024] | 31.9 |
| anytouch_vitl14 | tactile | ok | cpu | touch_anytouch | 305237012 | missing 0 / unexpected 0 | cls_projected: [1, 768]; patch_mean_final: [1, 768] | 19.7 |
| t3_large | tactile | ok | cpu | touch_probe | 189935616 | missing 0 / unexpected 0 | cls_final: [1, 1024]; patch_mean_final: [1, 1024] | 2.9 |
| dinov2_vitb14_tactile | tactile | ok | cpu | touch_probe | 86580480 | missing 0 / unexpected 0 | n_tokens: [1, 257, 768]; num_register_tokens: None; patch_mean_L3: [1, 768]; patch_mean_final: [1, 768] | 7.6 |
| mae_vitb16_tactile | tactile | ok | cpu | touch_probe | 85798656 | missing 0 / unexpected 0 | mae_identity_order: None; n_tokens: [1, 197, 768]; patch_mean_L3: [1, 768]; patch_mean_final: [1, 768] | 4.7 |
| ijepa_vith14_tactile | tactile | ok | cpu | touch_probe | 630762240 | missing 0 / unexpected 0 | n_tokens: [1, 256, 1280]; patch_mean_L8: [1, 1280]; patch_mean_final: [1, 1280] | 9.0 |
| vjepa1_vitl16_tactile | tactile | ok | cpu | touch_probe | 305490944 | missing 0 / unexpected 0 | n_tokens: [1, 1568, 1024]; patch_mean_L12: [1, 1024]; patch_mean_L18: [1, 1024]; patch_mean_L24: [1, 1024] | 11.4 |
| random_sparsh_dino_vitb | tactile | ok | cpu | touch_probe | 86255616 | missing 0 / unexpected 0 | patch_mean_final: [1, 768] | 1.3 |
