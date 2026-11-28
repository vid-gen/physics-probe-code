# Model sources and loading configurations

This file lists every third-party backbone whose frozen features are evaluated in the paper, with the official entry point, the exact revision, the license, the weight files, and the loading configuration used for feature extraction. `MODEL_SOURCES.csv` holds the same information in machine-readable form (one row per backbone; multi-file fields are `;`-separated and aligned).

Locators: `hf:<repo>@<revision>:<file>` identifies a Hugging Face file; `model_root:<path>` is relative to `MODEL_ROOT`. Some unversioned downloads have equivalent-weight revisions identified retrospectively; these are marked separately from download-time revisions.

Feature-extraction code is named by its module path inside the released code (`code/<area>/` holds the files; a leading run-directory name such as `paper_runs_20261105/` identifies the original run). Weight files are not redistributed; `model_root:` paths give our local layout only.

Load-check status: `ok` = weights loaded with an exact key match (any intentionally unused keys are listed in the record) and the forward pass produced finite outputs; see `model_loading/load_records/<model_key>.json`.


## Image foundation, geometry and segmentation models

| Model (paper) | Official entry | Checkpoint | Revision | License | Load check |
|---|---|---|---|---|---|
| DINOv3 ViT-S/16 | facebook/dinov3-vits16-pretrain-lvd1689m | model.safetensors | 114c1379950215c8b35dfcd4e90a5c251dde0d32 (equivalent-weight revision) | DINOv3 License | ok |
| DINOv3 ViT-B/16 | facebook/dinov3-vitb16-pretrain-lvd1689m | model.safetensors | 5931719e67bbdb9737e363e781fb0c67687896bc (equivalent-weight revision) | DINOv3 License | ok |
| DINOv3 ViT-L/16 | facebook/dinov3-vitl16-pretrain-lvd1689m | model.safetensors | ea8dc2863c51be0a264bab82070e3e8836b02d51 (equivalent-weight revision) | DINOv3 License | ok |
| DINOv3 ViT-H+/16 | facebook/dinov3-vith16plus-pretrain-lvd1689m | model.safetensors | c807c9eeea853df70aec4069e6f56b28ddc82acc (equivalent-weight revision) | DINOv3 License | ok |
| DINOv3 ViT-7B/16 | facebook/dinov3-vit7b16-pretrain-lvd1689m | model-00001..00006-of-00006.safetensors (sharded) | b80367753773648a6793235ab9c65cdbb029506f (equivalent-weight revision) | DINOv3 License | ok |
| MAE ViT-L/16 | facebook/vit-mae-large | pytorch_model.bin | 142cb8c25e1b1bc1769997a919aa1b5a2345a6b8 (equivalent-weight revision) | apache-2.0 | ok |
| SigLIP 2 Base (512) | google/siglip2-base-patch16-512 | model.safetensors | a89f5c5093f902bf39d3cd4d81d2c09867f0724b (equivalent-weight revision) | apache-2.0 | ok |
| SAM3 | facebook/sam3 | model.safetensors | 3c879f39826c281e95690f02c7821c4de09afae7 (equivalent-weight revision) | SAM License (model card: other) | ok |
| MoGe-2 ViT-L | Ruicheng/moge-2-vitl | model.pt | 39c4d5e957afe587e04eec59dc2bcc3be5ecd968 | see official entry (MoGe code: MIT) | ok |
| VGGT-1B | facebook/VGGT-1B | model.safetensors | 860abec7937da0a4c03c41d3c269c366e82abdf9 | cc-by-nc-4.0 (non-commercial VGGT-1B checkpoint; code: VGGT License) | ok |
| Video Depth Anything-B | depth-anything/Video-Depth-Anything-Base | video_depth_anything_vitb.pth | 7231d0c6e260f54f103eba5005d01f6efa4f43db | CC-BY-NC-4.0 (Base model; code Apache-2.0) | ok |

### DINOv3 ViT-S/16 (`dinov3_vits16`)

- **Used in:** Fig. model_size and Fig. model_size_full (DINOv3 backbone-size comparison: ABO mass, PACO material, Genesis friction mean speed and friction; final block)
- **Weight files:** model.safetensors
- **Sizes (bytes):** 86406384
- **Dtype:** float32 weights; autocast bfloat16
- **Input:** single_image: white-letterboxed square, 256 px (ABO mass) / 512 px (ABO and PACO material); genesis_video: 384 px frames, each frame encoded independently (batch 1); intphys2: not used in the paper
- **Preprocessing:** mean=[0.485, 0.456, 0.406]; std=[0.229, 0.224, 0.225]; resize=uint8 bilinear + antialias (torchvision) to the input side, /255, then ImageNet mean/std
- **Layers:** property_tables: candidate blocks [3, 6, 9, 12] (1-based), selected on validation; layerwise_and_model_size: every block output L01..L12; model-size figure uses the final block; definition: model.norm(hidden_states[l]) patch tokens (CLS + 4 register tokens removed); CLS = normed token 0
- **Pooling:** object-masked pooling over the patch grid: ABO mass = mask-coverage-weighted mean; material = mean of cells with coverage >= 0.5 (fallback: cell(s) with the largest positive coverage); Genesis: per-frame target-mask (exact-area coverage) weighted mean, averaged over the observed frames (ordered_target); global/delta pools also stored
- **Feature-extraction code:** mass_probe/v2_fair/models/dinov3.py;mass_probe/features/dinov3_adapter.py;mass_probe_scripts/v2_fair/00_extract.py;mass_probe/v2_fair/common.py;mass_probe_scripts/genesis/ei2_core.py;mass_probe_scripts/genesis/extract_ei2.py;paper_runs_20261106_layerwise/v2f_models/lw_v2f.py;paper_runs_20261106_layerwise/extract/extract_ei2_T.py
- **Wrapper / patch:** none (standard transformers AutoModel / DINOv3ViTModel); feature wrapper mass_probe/features/dinov3_adapter.py
- **Third-party code:** transformers==5.15.1 (pip)
- **Environment:** diffusion_encoder
- **Notes:** Weights came from the ModelScope mirror (branch master); the HF commit was not recorded at download time. The revision listed here identifies equivalent weights in the official repository.

### DINOv3 ViT-B/16 (`dinov3_vitb16`)

- **Used in:** Fig. model_size and Fig. model_size_full (DINOv3 backbone-size comparison: ABO mass, PACO material, Genesis friction mean speed and friction; final block)
- **Weight files:** model.safetensors
- **Sizes (bytes):** 342662192
- **Dtype:** float32 weights; autocast bfloat16
- **Input:** single_image: white-letterboxed square, 256 px (ABO mass) / 512 px (ABO and PACO material); genesis_video: 384 px frames, each frame encoded independently (batch 1); intphys2: not used in the paper
- **Preprocessing:** mean=[0.485, 0.456, 0.406]; std=[0.229, 0.224, 0.225]; resize=uint8 bilinear + antialias (torchvision) to the input side, /255, then ImageNet mean/std
- **Layers:** property_tables: candidate blocks [3, 6, 9, 12] (1-based), selected on validation; layerwise_and_model_size: every block output L01..L12; model-size figure uses the final block; definition: model.norm(hidden_states[l]) patch tokens (CLS + 4 register tokens removed); CLS = normed token 0
- **Pooling:** object-masked pooling over the patch grid: ABO mass = mask-coverage-weighted mean; material = mean of cells with coverage >= 0.5 (fallback: cell(s) with the largest positive coverage); Genesis: per-frame target-mask (exact-area coverage) weighted mean, averaged over the observed frames (ordered_target); global/delta pools also stored
- **Feature-extraction code:** mass_probe/v2_fair/models/dinov3.py;mass_probe/features/dinov3_adapter.py;mass_probe_scripts/v2_fair/00_extract.py;mass_probe/v2_fair/common.py;mass_probe_scripts/genesis/ei2_core.py;mass_probe_scripts/genesis/extract_ei2.py;paper_runs_20261106_layerwise/v2f_models/lw_v2f.py;paper_runs_20261106_layerwise/extract/extract_ei2_T.py
- **Wrapper / patch:** none (standard transformers AutoModel / DINOv3ViTModel); feature wrapper mass_probe/features/dinov3_adapter.py
- **Third-party code:** transformers==5.15.1 (pip)
- **Environment:** diffusion_encoder
- **Notes:** Weights came from the ModelScope mirror (branch master); the HF commit was not recorded at download time. The revision listed here identifies equivalent weights in the official repository.

### DINOv3 ViT-L/16 (`dinov3_vitl16`)

- **Used in:** Table app_visual_models; Table properties (ABO mass, ABO/PACO material); Table dynamics (Genesis); six-model analyses (readout, layer, observation-control, event, intervention; Fig. model_layers; IntPhys2 Table app_intphys_readouts); Fig. model_size and Fig. model_size_full (DINOv3 backbone-size comparison: ABO mass, PACO material, Genesis friction mean speed and friction; final block)
- **Weight files:** model.safetensors
- **Sizes (bytes):** 1212559808
- **Dtype:** float32 weights; autocast bfloat16
- **Input:** single_image: white-letterboxed square, 256 px (ABO mass) / 512 px (ABO and PACO material); genesis_video: 384 px frames, each frame encoded independently (batch 1); intphys2: 384 px cache frames 0,2,...,62
- **Preprocessing:** mean=[0.485, 0.456, 0.406]; std=[0.229, 0.224, 0.225]; resize=uint8 bilinear + antialias (torchvision) to the input side, /255, then ImageNet mean/std
- **Layers:** property_tables: candidate blocks [6, 12, 18, 24] (1-based), selected on validation; layerwise_and_model_size: every block output L01..L24; model-size figure uses the final block; definition: model.norm(hidden_states[l]) patch tokens (CLS + 4 register tokens removed); CLS = normed token 0
- **Pooling:** object-masked pooling over the patch grid: ABO mass = mask-coverage-weighted mean; material = mean of cells with coverage >= 0.5 (fallback: cell(s) with the largest positive coverage); Genesis: per-frame target-mask (exact-area coverage) weighted mean, averaged over the observed frames (ordered_target); global/delta pools also stored; IntPhys2: per-frame spatial mean and exact-area 4x4 grid means for cache frames 0,2,...,62 (32 temporal positions)
- **Feature-extraction code:** mass_probe/v2_fair/models/dinov3.py;mass_probe/features/dinov3_adapter.py;mass_probe_scripts/v2_fair/00_extract.py;mass_probe/v2_fair/common.py;mass_probe_scripts/genesis/ei2_core.py;mass_probe_scripts/genesis/extract_ei2.py;paper_runs_20261106_layerwise/v2f_models/lw_v2f.py;paper_runs_20261106_layerwise/extract/extract_ei2_T.py;mass_probe_scripts/intphys/T04/run_row.py;mass_probe/intphys/frame_io.py
- **Wrapper / patch:** none (standard transformers AutoModel / DINOv3ViTModel); feature wrapper mass_probe/features/dinov3_adapter.py
- **Third-party code:** transformers==5.15.1 (pip)
- **Environment:** diffusion_encoder
- **Notes:** Weights came from the ModelScope mirror (branch master); the HF commit was not recorded at download time. The revision listed here identifies equivalent weights in the official repository. IntPhys2 features: per-frame encoder (each cache frame encoded independently).

### DINOv3 ViT-H+/16 (`dinov3_vith16plus`)

- **Used in:** Fig. model_size and Fig. model_size_full (DINOv3 backbone-size comparison: ABO mass, PACO material, Genesis friction mean speed and friction; final block)
- **Weight files:** model.safetensors
- **Sizes (bytes):** 3362432800
- **Dtype:** float32 weights; autocast bfloat16
- **Input:** single_image: white-letterboxed square, 256 px (ABO mass) / 512 px (ABO and PACO material); genesis_video: 384 px frames, each frame encoded independently (batch 1); intphys2: not used in the paper
- **Preprocessing:** mean=[0.485, 0.456, 0.406]; std=[0.229, 0.224, 0.225]; resize=uint8 bilinear + antialias (torchvision) to the input side, /255, then ImageNet mean/std
- **Layers:** property_tables: candidate blocks [8, 16, 24, 32] (1-based), selected on validation; layerwise_and_model_size: every block output L01..L32; model-size figure uses the final block; definition: model.norm(hidden_states[l]) patch tokens (CLS + 4 register tokens removed); CLS = normed token 0
- **Pooling:** object-masked pooling over the patch grid: ABO mass = mask-coverage-weighted mean; material = mean of cells with coverage >= 0.5 (fallback: cell(s) with the largest positive coverage); Genesis: per-frame target-mask (exact-area coverage) weighted mean, averaged over the observed frames (ordered_target); global/delta pools also stored
- **Feature-extraction code:** mass_probe/v2_fair/models/dinov3.py;mass_probe/features/dinov3_adapter.py;mass_probe_scripts/v2_fair/00_extract.py;mass_probe/v2_fair/common.py;mass_probe_scripts/genesis/ei2_core.py;mass_probe_scripts/genesis/extract_ei2.py;paper_runs_20261106_layerwise/v2f_models/lw_v2f.py;paper_runs_20261106_layerwise/extract/extract_ei2_T.py
- **Wrapper / patch:** none (standard transformers AutoModel / DINOv3ViTModel); feature wrapper mass_probe/features/dinov3_adapter.py
- **Third-party code:** transformers==5.15.1 (pip)
- **Environment:** diffusion_encoder
- **Notes:** Weights came from the ModelScope mirror (branch master); the HF commit was not recorded at download time. The revision listed here identifies equivalent weights in the official repository.

### DINOv3 ViT-7B/16 (`dinov3_vit7b16`)

- **Used in:** Fig. model_size and Fig. model_size_full (DINOv3 backbone-size comparison: ABO mass, PACO material, Genesis friction mean speed and friction; final block)
- **Weight files:** model-00001-of-00006.safetensors;model-00002-of-00006.safetensors;model-00003-of-00006.safetensors;model-00004-of-00006.safetensors;model-00005-of-00006.safetensors;model-00006-of-00006.safetensors
- **Sizes (bytes):** 4980241600;4967510232;4967510568;4967543448;4967543320;2013860920
- **Dtype:** float32 weights; autocast bfloat16
- **Input:** single_image: white-letterboxed square, 256 px (ABO mass) / 512 px (ABO and PACO material); genesis_video: 384 px frames, each frame encoded independently (batch 1); intphys2: not used in the paper
- **Preprocessing:** mean=[0.485, 0.456, 0.406]; std=[0.229, 0.224, 0.225]; resize=uint8 bilinear + antialias (torchvision) to the input side, /255, then ImageNet mean/std
- **Layers:** property_tables: candidate blocks [10, 20, 30, 40] (1-based), selected on validation; layerwise_and_model_size: every block output L01..L40; model-size figure uses the final block; definition: model.norm(hidden_states[l]) patch tokens (CLS + 4 register tokens removed); CLS = normed token 0
- **Pooling:** object-masked pooling over the patch grid: ABO mass = mask-coverage-weighted mean; material = mean of cells with coverage >= 0.5 (fallback: cell(s) with the largest positive coverage); Genesis: per-frame target-mask (exact-area coverage) weighted mean, averaged over the observed frames (ordered_target); global/delta pools also stored
- **Feature-extraction code:** mass_probe/v2_fair/models/dinov3.py;mass_probe/features/dinov3_adapter.py;mass_probe_scripts/v2_fair/00_extract.py;mass_probe/v2_fair/common.py;mass_probe_scripts/genesis/ei2_core.py;mass_probe_scripts/genesis/extract_ei2.py;paper_runs_20261106_layerwise/v2f_models/lw_v2f.py;paper_runs_20261106_layerwise/extract/extract_ei2_T.py
- **Wrapper / patch:** none (standard transformers AutoModel / DINOv3ViTModel); feature wrapper mass_probe/features/dinov3_adapter.py
- **Third-party code:** transformers==5.15.1 (pip)
- **Environment:** diffusion_encoder
- **Notes:** Weights came from the ModelScope mirror (branch master); the HF commit was not recorded at download time. The revision listed here identifies equivalent weights in the official repository.

### MAE ViT-L/16 (`mae_vitl16`)

- **Used in:** Table app_visual_models; Table properties (ABO mass, ABO/PACO material)
- **Weight files:** pytorch_model.bin
- **Sizes (bytes):** 1318371301
- **Dtype:** float32 weights; autocast bfloat16
- **Input:** single_image: white-letterboxed square, 256 px (ABO mass) / 512 px (material); mask_ratio=0, noise=arange (all patches, row-major), interpolate_pos_encoding=True
- **Preprocessing:** mean=[0.485, 0.456, 0.406]; std=[0.229, 0.224, 0.225]; resize=uint8 bilinear + antialias (torchvision), /255, ImageNet mean/std
- **Layers:** property_tables: candidate blocks [6, 12, 18, 24], selected on validation; definition: model.layernorm(hidden_states[l]) patch tokens; CLS removed
- **Pooling:** object-masked pooling over the patch grid: ABO mass = mask-coverage-weighted mean; material = mean of cells with coverage >= 0.5 (fallback: cell(s) with the largest positive coverage)
- **Feature-extraction code:** mass_probe/v2_fair/models/mae.py;mass_probe_scripts/v2_fair/00_extract.py;mass_probe/v2_fair/common.py
- **Wrapper / patch:** standard transformers ViTMAEModel with mask_ratio=0 and noise=arange (mass_probe/v2_fair/models/mae.py)
- **Third-party code:** transformers==5.15.1 (pip)
- **Environment:** diffusion_encoder
- **Notes:** Weights came from the ModelScope mirror (branch master); the HF commit was not recorded at download time. The revision listed here identifies equivalent weights in the official repository. Uses ViTMAEForPreTraining; decoder tensors are unused.

### SigLIP 2 Base (512) (`siglip2_base_512`)

- **Used in:** Table app_visual_models; Table properties (ABO mass, ABO/PACO material)
- **Weight files:** model.safetensors
- **Sizes (bytes):** 1503344520
- **Dtype:** float32 weights; autocast bfloat16
- **Input:** single_image: white-letterboxed square, fixed 512 px for mass and material (32x32 grid)
- **Preprocessing:** mean=[0.5, 0.5, 0.5]; std=[0.5, 0.5, 0.5]; resize=uint8 bicubic + antialias (torchvision), /255, mean=std=0.5
- **Layers:** property_tables: candidate blocks [3, 6, 9, 12], selected on validation; definition: encoder.layers[l-1] output passed through post_layernorm (same as last_hidden_state for the final block)
- **Pooling:** object-masked pooling over the patch grid: ABO mass = mask-coverage-weighted mean; material = mean of cells with coverage >= 0.5 (fallback: cell(s) with the largest positive coverage)
- **Feature-extraction code:** mass_probe/v2_fair/models/siglip2.py;mass_probe/v2_fair/models/_e_b_base.py;mass_probe_scripts/v2_fair/00_extract.py;mass_probe/v2_fair/common.py
- **Wrapper / patch:** standard transformers SiglipVisionModel with block hooks + post_layernorm (mass_probe/v2_fair/models/siglip2.py)
- **Third-party code:** transformers==5.15.1 (pip)
- **Environment:** diffusion_encoder
- **Notes:** Weights came from the ModelScope mirror (branch master); the HF commit was not recorded at download time. The revision listed here identifies equivalent weights in the official repository.

### SAM3 (`sam3`)

- **Used in:** Table app_visual_models; Table properties; Table dynamics (Genesis)
- **Weight files:** model.safetensors
- **Sizes (bytes):** 3439938512
- **Dtype:** float32 weights; autocast bfloat16
- **Input:** single_image: white-letterboxed square, 1008 px (72x72 grid) for mass and material; genesis_video: 384 px frames upsampled to 1008, each frame independent
- **Preprocessing:** mean=[0.5, 0.5, 0.5]; std=[0.5, 0.5, 0.5]; resize=uint8 bilinear + antialias (torchvision), /255, mean=std=0.5
- **Layers:** property_tables: candidate backbone blocks [8, 16, 24, 32], selected on validation; definition: backbone.layers[l-1] output (windowed blocks un-partitioned), no post-norm; FPN neck not used
- **Pooling:** object-masked pooling over the patch grid: ABO mass = mask-coverage-weighted mean; material = mean of cells with coverage >= 0.5 (fallback: cell(s) with the largest positive coverage); Genesis: per-frame target-mask (exact-area coverage) weighted mean, averaged over the observed frames (ordered_target); global/delta pools also stored
- **Feature-extraction code:** mass_probe/v2_fair/models/sam3.py;mass_probe/v2_fair/models/_e_b_base.py;mass_probe_scripts/v2_fair/00_extract.py;mass_probe/v2_fair/common.py;mass_probe_scripts/genesis/ei2_core.py;mass_probe_scripts/genesis/extract_ei2.py
- **Wrapper / patch:** standard transformers Sam3VisionModel; only detector_model.vision_encoder.* tensors are streamed from the full checkpoint (mass_probe/v2_fair/models/sam3.py)
- **Third-party code:** transformers==5.15.1 (pip)
- **Environment:** diffusion_encoder
- **Notes:** Earlier runs used the pinned HF download; later runs used the equivalent ModelScope copy. The official HF repository requires access.

### MoGe-2 ViT-L (`moge2_vitl`)

- **Used in:** Table app_visual_models; Table properties; Table dynamics (Genesis)
- **Weight files:** model.pt
- **Sizes (bytes):** 1305030700
- **Dtype:** float32; no autocast
- **Input:** single_image: white-letterboxed square, 252 px (ABO mass, 18x18) / 504 px (material); genesis_video: 384 px frames resized to 378 px, each frame independent
- **Preprocessing:** mean=[0.485, 0.456, 0.406]; std=[0.229, 0.224, 0.225]; resize=PIL bicubic to the input side, /255, ImageNet mean/std
- **Layers:** property_tables: candidate backbone blocks [6, 12, 18, 24], selected on validation; definition: encoder.backbone.get_intermediate_layers(n=[5,11,17,23], norm=True) patch tokens
- **Pooling:** object-masked pooling over the patch grid: ABO mass = mask-coverage-weighted mean; material = mean of cells with coverage >= 0.5 (fallback: cell(s) with the largest positive coverage); Genesis: per-frame target-mask (exact-area coverage) weighted mean, averaged over the observed frames (ordered_target); global/delta pools also stored
- **Feature-extraction code:** mass_probe/v2_fair/models/moge2.py;mass_probe/v2_fair/models/_e_b_base.py;mass_probe_scripts/v2_fair/00_extract.py;mass_probe/v2_fair/common.py;mass_probe_scripts/genesis/ei2_core.py;mass_probe_scripts/genesis/extract_ei2.py
- **Wrapper / patch:** unmodified MoGe repository; adapter mass_probe/v2_fair/models/moge2.py (fp32, backbone get_intermediate_layers)
- **Third-party code:** https://github.com/microsoft/MoGe @ 74fbce054ebed49800de42d0ad0e83495065719a; utils3d==0.1.3, einops==0.8.2 (pip --no-deps --target)
- **Environment:** diffusion_encoder
- **Notes:** Loads with MoGeModel.from_pretrained (strict=False inside MoGe). The adapter aborts when encoder weights are missing. The model-card license was not cached.

### VGGT-1B (`vggt_1b`)

- **Used in:** Table app_visual_models; Table properties; Table dynamics (Genesis); six-model analyses (readout, layer, observation-control, event, intervention; Fig. model_layers; IntPhys2 Table app_intphys_readouts)
- **Weight files:** model.safetensors
- **Sizes (bytes):** 5026367224
- **Dtype:** float32; no autocast; TF32 off
- **Input:** single_image: white-letterboxed square, 518 px (37x37 grid), one view per forward; genesis_video: 384 px frames upsampled to 518, each frame as an independent single view; intphys2: 384 px cache frames 0,2,...,62 upsampled to 518, one view per forward
- **Preprocessing:** resize=uint8 bilinear + antialias (torchvision), /255; RGB in [0,1] is fed directly, the Aggregator applies ImageNet normalization internally
- **Layers:** property_tables: enc (patch-encoder output) and aggregator block pairs [6, 12, 18, 24], selected on validation; layerwise: enc + L1..L24; definition: enc = DINOv2 patch encoder x_norm_patchtokens (1024-d); Lk = aggregator block-pair k output, concatenation of frame- and global-attention outputs (2048-d), first 5 special tokens removed, no final norm
- **Pooling:** object-masked pooling over the patch grid: ABO mass = mask-coverage-weighted mean; material = mean of cells with coverage >= 0.5 (fallback: cell(s) with the largest positive coverage); Genesis: per-frame target-mask (exact-area coverage) weighted mean, averaged over the observed frames (ordered_target); global/delta pools also stored; IntPhys2: per-frame spatial mean and exact-area 4x4 grid means for cache frames 0,2,...,62 (32 temporal positions)
- **Feature-extraction code:** mass_probe/v2_fair/models/vggt.py;mass_probe/v2_fair/models/_e_b_base.py;mass_probe_scripts/v2_fair/00_extract.py;mass_probe/v2_fair/common.py;mass_probe_scripts/genesis/ei2_core.py;mass_probe_scripts/genesis/extract_ei2.py;paper_runs_20261106_layerwise/v2f_models/lw_v2f.py;paper_runs_20261106_layerwise/extract/extract_ei2_T.py;mass_probe_scripts/intphys/T04/run_row.py;mass_probe/intphys/frame_io.py;release_geometry_seg/code/r2_intphys/extract_t04.py
- **Wrapper / patch:** unmodified vggt repository; only the Aggregator is built and the aggregator.* tensors are loaded strictly (mass_probe/v2_fair/models/vggt.py; all-layer variant paper_runs_20261106_layerwise/v2f_models/lw_v2f.py)
- **Third-party code:** https://github.com/facebookresearch/vggt @ a288dd0f14786c93483e45524328726ab7b1b4ce
- **Environment:** diffusion_encoder
- **Notes:** Extraction used facebookresearch/vggt at a288dd0. Later IntPhys2 features used the frozen per-frame extractor in release_geometry_seg/code/r2_intphys/extract_t04.py.

### Video Depth Anything-B (`video_depth_anything_vitb`)

- **Used in:** Table app_visual_models; Table properties (ABO mass, ABO/PACO material); Table app_native_depth (native depth head)
- **Weight files:** video_depth_anything_vitb.pth
- **Sizes (bytes):** 458247082
- **Dtype:** float32 weights; autocast float16 (CUDA autocast in the paper runs; the CPU load check runs fp32); TF32 off
- **Input:** single_image: white-letterboxed square, 504 px, each image as a length-1 video (T=1), batch 1; native_depth: official transform (518 px short side, multiple of 14, OpenCV cubic), official infer_video_depth (32-frame windows) and streaming inference
- **Preprocessing:** mean=[0.485, 0.456, 0.406]; std=[0.229, 0.224, 0.225]; resize=uint8 bilinear + antialias (torchvision) to 504, ImageNet mean/std
- **Layers:** property_tables: four temporal-module outputs of the DPT depth head (128 channels): post_motion0_layer3_rn, post_motion1_layer4_rn, post_motion2_path4, post_motion3_path3; selected on validation; native_depth: depth head output (relative disparity)
- **Pooling:** object-masked pooling over the patch grid: ABO mass = mask-coverage-weighted mean; material = mean of cells with coverage >= 0.5 (fallback: cell(s) with the largest positive coverage); native depth: per-sequence disparity alignment (see evaluation code)
- **Feature-extraction code:** release_geometry_seg/code/vda/vda_gs.py;release_geometry_seg/code/R1/gs_vda_v2f.py;mass_probe_scripts/v2_fair/00_extract.py;release_geometry_seg/code/vda_native/vn_infer.py
- **Wrapper / patch:** unmodified Video-Depth-Anything repository; forward hooks on the four temporal modules in release_geometry_seg/code/vda/vda_gs.py, single-image wrapper release_geometry_seg/code/R1/gs_vda_v2f.py
- **Third-party code:** https://github.com/DepthAnything/Video-Depth-Anything @ 4f5ae23172ba60fd7bc11ef671cca678842c7072; einops==0.4.1, easydict (pip --target)
- **Environment:** diffusion_encoder
- **Notes:** Paper runs used CUDA fp16 autocast; the CPU loading check uses fp32. Native depth uses the same checkpoint with video_depth_stream.VideoDepthAnything. Single-image inputs use 504 px: 518 px produces a 19x19 layer4_rn grid that does not tile the image.

## Video foundation models and the Qwen3-VL vision tower

| Model (paper) | Official entry | Checkpoint | Revision | License | Load check |
|---|---|---|---|---|---|
| V-JEPA 2 ViT-L | https://huggingface.co/facebook/vjepa2-vitl-fpc64-256 | model.safetensors (+config.json, video_preprocessor_config.json) | b3c1679b7c34d3255ef3547f27c7b226aefab26f | apache-2.0 (HF model card of the V-JEPA 2 family; verify on entry) | ok |
| V-JEPA 2 ViT-g (256) | https://huggingface.co/facebook/vjepa2-vitg-fpc64-256 | model.safetensors (+config.json, video_preprocessor_config.json) | 875c192b7b704b87d1e1d99345769632dd5f739a | apache-2.0 (HF model card of the V-JEPA 2 family; verify on entry) | ok |
| V-JEPA 2.1 ViT-B | https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt (listed in https://github.com/facebookresearch/vjepa2) | vjepa2_1_vitb_dist_vitG_384.pt (key 'ema_encoder') | Direct download without versioning. | MIT (facebookresearch/vjepa2 repository license) | ok |
| V-JEPA 2.1 ViT-L | https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt (listed in https://github.com/facebookresearch/vjepa2) | vjepa2_1_vitl_dist_vitG_384.pt (key 'ema_encoder', plus 'predictor') | Direct download without versioning. | MIT (facebookresearch/vjepa2 repository license) | ok |
| V-JEPA 2.1 ViT-g | https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitg_384.pt (listed in https://github.com/facebookresearch/vjepa2) | vjepa2_1_vitg_384.pt (key 'target_encoder') | Direct download without versioning. | MIT (facebookresearch/vjepa2 repository license) | ok |
| V-JEPA 2.1 ViT-G | https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitG_384.pt (listed in https://github.com/facebookresearch/vjepa2) | vjepa2_1_vitG_384.pt (key 'target_encoder') | Direct download without versioning. | MIT (facebookresearch/vjepa2 repository license) | ok |
| VideoMAEv2 ViT-g | https://huggingface.co/OpenGVLab/VideoMAE2 (code https://github.com/OpenGVLab/VideoMAEv2) | mae-g/vit_g_hybrid_pt_1200e_k710_ft.pth (K710 fine-tuned) | 706cc172d65ebd4dedbee3f9c0183a93df9fa125 | see official entry (code: MIT) | ok |
| VideoPrism Large | https://huggingface.co/google/videoprism-large-f8r288 (code https://github.com/google-deepmind/videoprism) | flax_large_f8r288_repeated.npz (videoprism_public_v1_large) | 8e5ab1916e7930896d38f67f4afb92642b316986 | apache-2.0 (HF model card) | ok |
| Qwen3-VL-8B (visual) | https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct | model-00004-of-00004.safetensors, tensors model.visual.* (vision tower before the merger) | 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b | apache-2.0 | ok |

### V-JEPA 2 ViT-L (`vjepa2_vitl_256`)

- **Used in:** Physion++ target-mass and observed mean-speed readouts (Tables F.1, F.8)
- **Weight files:** model.safetensors
- **Sizes (bytes):** 1303947864
- **Dtype:** bfloat16 weights + bfloat16 autocast (ImageNet normalisation in float32)
- **Input:** 384-pixel frames (checkpoint pretrained at 256); clip lengths per analysis (Appendix input controls); images repeated 16x
- **Preprocessing:** RGB in [0,1], ImageNet mean/std; 384-pixel frames (checkpoint pretrained at 256); RoPE position ids follow the true 24x24 token grid (venc/vjepa.py _true_grid_position_ids) because the encoded grid differs from the 16x16 config grid; images repeated 16 times
- **Layers:** outputs of encoder blocks 0..23 (residual stream before the final norm); layer chosen per task on validation
- **Pooling:** per-analysis spatial/temporal pooling of block outputs (see readout configs)
- **Feature-extraction code:** release_video_encoders/code/venc/{registry.py,common.py,vjepa.py}; experiment drivers in release_video_encoders/code/exp_{genesis,intphys,physionpp,ssv2,spins} and paper_runs_20261105/A (single-image, v2f_models/venc_v2f.py), paper_runs_20261106_layerwise (layer-wise)
- **Wrapper / patch:** venc/vjepa.py VJEPA2HF: transformers VJEPA2Model; per-block forward; RoPE ids replaced by the true-grid rule when the 384-pixel grid differs from the 256 config grid (in-process, library untouched)
- **Third-party code:** transformers==5.15.1; torch==2.6.0+cu124 (pip)
- **Environment:** vjepa_probe
- **Notes:** Weights downloaded from the pinned HF revision into a flat directory.

### V-JEPA 2 ViT-g (256) (`vjepa2_vitg_256`)

- **Used in:** Genesis state/parameter comparison (Table dynamics)
- **Weight files:** model.safetensors
- **Sizes (bytes):** 4138311608
- **Dtype:** bfloat16 weights + bfloat16 autocast (ImageNet normalisation in float32)
- **Input:** 384-pixel frames (checkpoint pretrained at 256); clip lengths per analysis (Appendix input controls); images repeated 16x
- **Preprocessing:** RGB in [0,1], ImageNet mean/std; 384-pixel frames (checkpoint pretrained at 256); RoPE position ids follow the true 24x24 token grid (venc/vjepa.py _true_grid_position_ids) because the encoded grid differs from the 16x16 config grid; images repeated 16 times
- **Layers:** outputs of encoder blocks 0..39 (residual stream before the final norm); layer chosen per task on validation
- **Pooling:** per-analysis spatial/temporal pooling of block outputs (see readout configs)
- **Feature-extraction code:** release_video_encoders/code/venc/{registry.py,common.py,vjepa.py}; experiment drivers in release_video_encoders/code/exp_{genesis,intphys,physionpp,ssv2,spins} and paper_runs_20261105/A (single-image, v2f_models/venc_v2f.py), paper_runs_20261106_layerwise (layer-wise)
- **Wrapper / patch:** venc/vjepa.py VJEPA2HF: transformers VJEPA2Model; per-block forward; RoPE ids replaced by the true-grid rule when the 384-pixel grid differs from the 256 config grid (in-process, library untouched)
- **Third-party code:** transformers==5.15.1; torch==2.6.0+cu124 (pip)
- **Environment:** vjepa_probe
- **Notes:** Weights downloaded from the pinned HF revision into a flat directory.

### V-JEPA 2.1 ViT-B (`vjepa21_vitb`)

- **Used in:** model-size figure (Fig. model_size, Fig. model_size_full)
- **Weight files:** vjepa2_1_vitb_dist_vitG_384.pt
- **Sizes (bytes):** 1664223428
- **Dtype:** bfloat16 weights + bfloat16 autocast
- **Input:** single-image object properties: 256-pixel input (ABO mass, 16x16 tokens) and 512-pixel input (material, 32x32 tokens); 384-pixel frames, tubelet 2; single images through the native image tokenizer; IntPhys2 first 64 frames; native predictor 64-frame clips with 32-frame context
- **Preprocessing:** RGB in [0,1], ImageNet mean/std; keys stripped of 'module.'/'backbone.'; single images use the native image tokenizer (patch_embed_img + img_mod_embed)
- **Layers:** object-property tables: candidate block outputs [3, 6, 9, 12] (1-based, residual stream before the final norm), selected on validation; model-size figure: every block; video analyses (Genesis/IntPhys2/SSv2/Physion++): outputs of encoder blocks 0..11; layer chosen per task on validation
- **Pooling:** images: object-mask coverage-weighted mean (mass) or mean over cells with coverage>=0.5 (material), after averaging temporal slices (VideoMAEv2 repeated image gives 8 slices); video: per-analysis spatial/temporal pooling (see readout configs)
- **Feature-extraction code:** release_video_encoders/code/venc/{registry.py,common.py,vjepa.py}; experiment drivers in release_video_encoders/code/exp_{genesis,intphys,physionpp,ssv2,spins} and paper_runs_20261105/v2f_models/venc_v2f.py (single-image adapter), paper_runs_20261106_layerwise (layer-wise)
- **Wrapper / patch:** venc/vjepa.py VJEPA21 (official constructor, strict+assign load)
- **Third-party code:** https://github.com/facebookresearch/vjepa2@204698b45b3712590f06245fbfba32d3be539812 (app/vjepa_2_1 models)
- **Environment:** vjepa_probe
- **Notes:** Checked on 2026-11-26: the multipart MD5 ETag (8 MiB parts) computed from the local file equals the ETag served for the official URL, and the sizes match. ViT-B/L are students distilled from ViT-G (ema_encoder);

### V-JEPA 2.1 ViT-L (`vjepa21_vitl`)

- **Used in:** object properties (Table properties), six-model readout/layer/observation-control/event/intervention analyses, SSv2, IntPhys2, Physion++, model-size figure; native predictor analyses
- **Weight files:** vjepa2_1_vitl_dist_vitG_384.pt
- **Sizes (bytes):** 5151198524
- **Dtype:** bfloat16 weights + bfloat16 autocast
- **Input:** single-image object properties: 256-pixel input (ABO mass, 16x16 tokens) and 512-pixel input (material, 32x32 tokens); 384-pixel frames, tubelet 2; single images through the native image tokenizer; IntPhys2 first 64 frames; native predictor 64-frame clips with 32-frame context
- **Preprocessing:** RGB in [0,1], ImageNet mean/std; keys stripped of 'module.'/'backbone.'; single images use the native image tokenizer (patch_embed_img + img_mod_embed)
- **Layers:** object-property tables: candidate block outputs [6, 12, 18, 24] (1-based, residual stream before the final norm), selected on validation; layer-wise analyses: every block; model-size figure: every block; video analyses (Genesis/IntPhys2/SSv2/Physion++): outputs of encoder blocks 0..23; layer chosen per task on validation
- **Pooling:** images: object-mask coverage-weighted mean (mass) or mean over cells with coverage>=0.5 (material), after averaging temporal slices (VideoMAEv2 repeated image gives 8 slices); video: per-analysis spatial/temporal pooling (see readout configs)
- **Feature-extraction code:** release_video_encoders/code/venc/{registry.py,common.py,vjepa.py}; experiment drivers in release_video_encoders/code/exp_{genesis,intphys,physionpp,ssv2,spins} and paper_runs_20261105/v2f_models/venc_v2f.py (single-image adapter), paper_runs_20261106_layerwise (layer-wise); native predictor: paper_runs_20261105/native/relations/native_core.py and D/native/friction/native_fric.py
- **Wrapper / patch:** venc/vjepa.py VJEPA21 (official constructor, strict+assign load); native predictor core paper_runs_20261105/native/relations/native_core.py
- **Third-party code:** https://github.com/facebookresearch/vjepa2@204698b45b3712590f06245fbfba32d3be539812 (app/vjepa_2_1 models)
- **Environment:** vjepa_probe
- **Notes:** Checked on 2026-11-26: the multipart MD5 ETag (8 MiB parts) computed from the local file equals the ETag served for the official URL, and the sizes match. ViT-B/L are students distilled from ViT-G (ema_encoder);

### V-JEPA 2.1 ViT-g (`vjepa21_vitg`)

- **Used in:** model-size figure
- **Weight files:** vjepa2_1_vitg_384.pt
- **Sizes (bytes):** 16878318788
- **Dtype:** bfloat16 weights + bfloat16 autocast
- **Input:** single-image object properties: 256-pixel input (ABO mass, 16x16 tokens) and 512-pixel input (material, 32x32 tokens); 384-pixel frames, tubelet 2; single images through the native image tokenizer; IntPhys2 first 64 frames; native predictor 64-frame clips with 32-frame context
- **Preprocessing:** RGB in [0,1], ImageNet mean/std; keys stripped of 'module.'/'backbone.'; single images use the native image tokenizer (patch_embed_img + img_mod_embed)
- **Layers:** object-property tables: candidate block outputs [10, 20, 30, 40] (1-based, residual stream before the final norm), selected on validation; model-size figure: every block; video analyses (Genesis/IntPhys2/SSv2/Physion++): outputs of encoder blocks 0..39; layer chosen per task on validation
- **Pooling:** images: object-mask coverage-weighted mean (mass) or mean over cells with coverage>=0.5 (material), after averaging temporal slices (VideoMAEv2 repeated image gives 8 slices); video: per-analysis spatial/temporal pooling (see readout configs)
- **Feature-extraction code:** release_video_encoders/code/venc/{registry.py,common.py,vjepa.py}; experiment drivers in release_video_encoders/code/exp_{genesis,intphys,physionpp,ssv2,spins} and paper_runs_20261105/v2f_models/venc_v2f.py (single-image adapter), paper_runs_20261106_layerwise (layer-wise)
- **Wrapper / patch:** venc/vjepa.py VJEPA21 (official constructor, strict+assign load)
- **Third-party code:** https://github.com/facebookresearch/vjepa2@204698b45b3712590f06245fbfba32d3be539812 (app/vjepa_2_1 models)
- **Environment:** vjepa_probe
- **Notes:** Checked on 2026-11-26: the multipart MD5 ETag (8 MiB parts) computed from the local file equals the ETag served for the official URL, and the sizes match. target_encoder weights;

### V-JEPA 2.1 ViT-G (`vjepa21_vitG`)

- **Used in:** model-size figure; teacher targets in the native-predictor analyses
- **Weight files:** vjepa2_1_vitG_384.pt
- **Sizes (bytes):** 30238058912
- **Dtype:** bfloat16 weights + bfloat16 autocast
- **Input:** single-image object properties: 256-pixel input (ABO mass, 16x16 tokens) and 512-pixel input (material, 32x32 tokens); 384-pixel frames, tubelet 2; single images through the native image tokenizer; IntPhys2 first 64 frames; native predictor 64-frame clips with 32-frame context
- **Preprocessing:** RGB in [0,1], ImageNet mean/std; keys stripped of 'module.'/'backbone.'; single images use the native image tokenizer (patch_embed_img + img_mod_embed)
- **Layers:** object-property tables: candidate block outputs [12, 24, 36, 48] (1-based, residual stream before the final norm), selected on validation; model-size figure: every block; video analyses (Genesis/IntPhys2/SSv2/Physion++): outputs of encoder blocks 0..47; layer chosen per task on validation
- **Pooling:** images: object-mask coverage-weighted mean (mass) or mean over cells with coverage>=0.5 (material), after averaging temporal slices (VideoMAEv2 repeated image gives 8 slices); video: per-analysis spatial/temporal pooling (see readout configs)
- **Feature-extraction code:** release_video_encoders/code/venc/{registry.py,common.py,vjepa.py}; experiment drivers in release_video_encoders/code/exp_{genesis,intphys,physionpp,ssv2,spins} and paper_runs_20261105/v2f_models/venc_v2f.py (single-image adapter), paper_runs_20261106_layerwise (layer-wise); native predictor: paper_runs_20261105/native/relations/native_core.py and D/native/friction/native_fric.py
- **Wrapper / patch:** venc/vjepa.py VJEPA21 (official constructor, strict+assign load); native predictor core paper_runs_20261105/native/relations/native_core.py
- **Third-party code:** https://github.com/facebookresearch/vjepa2@204698b45b3712590f06245fbfba32d3be539812 (app/vjepa_2_1 models)
- **Environment:** vjepa_probe
- **Notes:** Uses target_encoder weights from the official download; the local checkpoint was assembled from download parts.

### VideoMAEv2 ViT-g (`videomaev2_g`)

- **Used in:** object properties (PACO material), Genesis comparison, Physion++
- **Weight files:** mae-g/vit_g_hybrid_pt_1200e_k710_ft.pth
- **Sizes (bytes):** 2025314665
- **Dtype:** bfloat16 weights + bfloat16 autocast
- **Input:** single-image object properties: 224-pixel input (ABO mass, 16x16 tokens) and 448-pixel input (material, 32x32 tokens); PACO 448-pixel images repeated 16x; Genesis 392-pixel clips; tubelet 2, patch 14
- **Preprocessing:** RGB in [0,1], ImageNet mean/std; built at native 16x224 and strictly loaded from checkpoint['module'] (classification head kept but unused); positional table interpolated (spatial bicubic, temporal linear) to the encoded grid; attention through SDPA with identical math
- **Layers:** object-property tables: candidate block outputs [10, 20, 30, 40] (1-based, residual stream before the final norm), selected on validation; video analyses (Genesis/IntPhys2/SSv2/Physion++): outputs of encoder blocks 0..39 (before fc_norm); layer chosen per task on validation
- **Pooling:** images: object-mask coverage-weighted mean (mass) or mean over cells with coverage>=0.5 (material), after averaging temporal slices (VideoMAEv2 repeated image gives 8 slices); video: per-analysis spatial/temporal pooling (see readout configs)
- **Feature-extraction code:** release_video_encoders/code/venc/{registry.py,common.py,videomae.py}; experiment drivers in release_video_encoders/code/exp_{genesis,intphys,physionpp,ssv2,spins} and paper_runs_20261105/v2f_models/venc_v2f.py (single-image adapter), paper_runs_20261106_layerwise (layer-wise)
- **Wrapper / patch:** venc/videomae.py: official modeling_finetune.py copy (third_party/videomaev2, MIT, unchanged) + positional-table interpolation + SDPA attention with identical math
- **Third-party code:** https://github.com/OpenGVLab/VideoMAEv2@29eab1e8a588d1b3ec0cdec7b03a86cca491b74b models/modeling_finetune.py
- **Environment:** vjepa_probe
- **Notes:** HF repo may require accepting terms before download.

### VideoPrism Large (`videoprism_l`)

- **Used in:** object properties (PACO material), Physion++
- **Weight files:** flax_large_f8r288_repeated.npz
- **Sizes (bytes):** 1415874784
- **Dtype:** JAX/flax, bfloat16 fprop, jax_default_matmul_precision=highest
- **Input:** single-image object properties: 288-pixel input (ABO mass, 16x16 tokens) and 576-pixel input (material, 32x32 tokens); PACO 576-pixel images; Genesis frames resized to 384 and zero-padded to 396 (patch 18)
- **Preprocessing:** RGB in [0,1] without normalisation; zero padding to a multiple of the 18-pixel patch; official position tables resized by the model
- **Layers:** object-property tables: candidate block outputs [7, 14, 21, 28] (1-based, residual stream before the final norm), selected on validation; video analyses (Genesis/IntPhys2/SSv2/Physion++): spatial blocks 1..24 and temporal blocks 1..4 (before the final layer norms), captured by re-running the official scan with per-layer outputs
- **Pooling:** images: object-mask coverage-weighted mean (mass) or mean over cells with coverage>=0.5 (material), after averaging temporal slices (VideoMAEv2 repeated image gives 8 slices); video: per-analysis spatial/temporal pooling (see readout configs)
- **Feature-extraction code:** release_video_encoders/code/venc/{registry.py,common.py,videoprism_jax.py}; experiment drivers in release_video_encoders/code/exp_{genesis,intphys,physionpp,ssv2,spins} and paper_runs_20261105/v2f_models/venc_v2f.py (single-image adapter), paper_runs_20261106_layerwise (layer-wise)
- **Wrapper / patch:** venc/videoprism_jax.py: in-process replacement of layers.Repeat.call_with_custom_method so the scan also returns per-layer outputs (package file unchanged; parity with the official forward checked)
- **Third-party code:** https://github.com/google-deepmind/videoprism@0f9f868a8bf433907d065e417f6a17fd736cee5d (pip install from git); jax==0.10.2; flax==0.12.8
- **Environment:** videoprism_jax
- **Notes:** JAX/flax model; runs in its own environment.

### Qwen3-VL-8B (visual) (`qwen3vl_8b_vis`)

- **Used in:** object properties, Genesis comparison, six-model analyses, SSv2, IntPhys2, Physion++
- **Weight files:** vision_only.safetensors (derived)
- **Sizes (bytes):** 1152811552
- **Dtype:** bfloat16 weights + bfloat16 autocast
- **Input:** single-image object properties: 256-pixel input (ABO mass, 16x16 tokens) and 512-pixel input (material, 32x32 tokens); single images duplicated to the 2-frame temporal patch; Genesis 384-pixel clips (two frames per temporal step); IntPhys2 first 64 frames
- **Preprocessing:** RGB in [0,1], processor mean/std 0.5/0.5, official 2x2-merge patch packing (equivalent to Qwen3VLVideoProcessor without resize/rescale)
- **Layers:** object-property tables: candidate block outputs [7, 14, 21, 27] (1-based, residual stream before the final norm), selected on validation; layer-wise analyses: every block; video analyses (Genesis/IntPhys2/SSv2/Physion++): outputs of vision blocks 0..26 before the merger (reordered to raster order); layer chosen per task on validation
- **Pooling:** images: object-mask coverage-weighted mean (mass) or mean over cells with coverage>=0.5 (material), after averaging temporal slices (VideoMAEv2 repeated image gives 8 slices); video: per-analysis spatial/temporal pooling (see readout configs)
- **Feature-extraction code:** release_video_encoders/code/venc/{registry.py,common.py,qwen.py}; experiment drivers in release_video_encoders/code/exp_{genesis,intphys,physionpp,ssv2,spins} and paper_runs_20261105/v2f_models/venc_v2f.py (single-image adapter), paper_runs_20261106_layerwise (layer-wise)
- **Wrapper / patch:** venc/qwen.py (Qwen3VLVisionModel strict load); vision_only.safetensors built by venc/tools/dl_weights.py (HTTP range copy of model.visual.* tensors, prefix stripped) or model_loading/tools/extract_qwen3vl_vision.py
- **Third-party code:** transformers==5.15.1; torch==2.6.0+cu124 (pip)
- **Environment:** vjepa_probe
- **Notes:** The derived visual-only file contains 351 model.visual.* tensors copied from official shard model-00004-of-00004.safetensors (byte span 1563493352-2716270024).

## Generative and world models

| Model (paper) | Official entry | Checkpoint | Revision | License | Load check |
|---|---|---|---|---|---|
| FLUX.1-schnell | black-forest-labs/FLUX.1-schnell (HF); local copy from ModelScope mirror AI-ModelScope/FLUX.1-schnell | diffusers layout: transformer (FluxTransformer2DModel), vae (AutoencoderKL), text_encoder (CLIP-L), text_encoder_2 (T5-XXL) | 169573f54945f633efbe126a40a5676b4228363c (equivalent-weight revision) | Apache-2.0 | ok |
| MiniMax-H3 | MiniMaxAI/MiniMax-H3 | diffusers root components transformer/ (MiniMaxH3Transformer3DModel, 33B, FL2VA/T2VA partition) + vae/ (AutoencoderKLMiniMaxH3, encoder only used) | 42ed227ee7df40d41602854ae760620d6eb651fe | MiniMax H3 Community License Agreement (other; territorial restrictions, see LICENSE in repo) | ok |
| LTX-2.5 (22B, video branch) | Lightricks/LTX-2.5 (HF split package); code https://github.com/Lightricks/LTX-2 | diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors (dev, non-distilled; video stream built only) + vae/ltx-2.5-video-vae-bf16.safetensors (encoder) + precomputed empty-prompt context | 49b093a39c19169a8a81721dcc541e07e945232f | LTX-2.x Community License Agreement (other) | ok |
| WoW-1-Wan-1.3B | X-Humanoid/WoW-1-Wan-1.3B-2M (WoW_video_dit.pt); code https://github.com/wow-world-model/wow-world-model; VAE + umT5 from Wan-AI/Wan2.1-T2V-1.3B-Diffusers | WoW_video_dit.pt (DeepSpeed bf16 DiT, 36 input channels) converted to diffusers WanTransformer3DModel; Wan2.1 VAE; umT5-XXL text encoder | 2a35e8dd9c17e83fa7eabcb15d79bf26da9cdb17 (WoW); Wan2.1 VAE and umT5: Wan-AI/Wan2.1-T2V-1.3B-Diffusers 0fad780a534b6463e45facd96134c9f345acfa5b (equivalent-weight revision) | WoW model card: MIT (repo LICENSE.txt is Apache-2.0 text); Wan2.1 VAE/umT5: Apache-2.0 | ok |
| Cosmos-Predict2.5-2B | nvidia/Cosmos-Predict2.5-2B (HF); local copy from ModelScope mirror nv-community/Cosmos-Predict2.5-2B | base/post-trained/81edfebe-bd6a-4039-8c1d-737df1a790bf_ema_bf16.pt (post-trained, Text2World) + robot/action-cond/cr1_empty_string_text_embeddings.pt + Wan2.1 VAE (diffusers AutoencoderKLWan; byte-identical to the repo tokenizer.pth) | 85f8ae7bfe8f5525c8d103429524dcf12f98bf7b (equivalent-weight revision); VAE: Wan-AI/Wan2.1-T2V-1.3B-Diffusers 0fad780a534b6463e45facd96134c9f345acfa5b (equivalent-weight revision) | NVIDIA Open Model License | ok |

### FLUX.1-schnell (`flux_schnell`)

- **Used in:** Appendix visual model table: object-property probing (ABO mass, ABO/PACO material)
- **Weight files:** transformer/diffusion_pytorch_model-00001-of-00003.safetensors;transformer/diffusion_pytorch_model-00002-of-00003.safetensors;transformer/diffusion_pytorch_model-00003-of-00003.safetensors;vae/diffusion_pytorch_model.safetensors;text_encoder/model.safetensors;text_encoder_2/model-00001-of-00002.safetensors;text_encoder_2/model-00002-of-00002.safetensors
- **Sizes (bytes):** 9962580296;9949328904;3870584832;167666902;246144352;4994582224;4530066360
- **Dtype:** transformer bf16 weights + bf16 autocast; VAE fp32; CLIP-L and T5-XXL bf16
- **Input:** single image, 256 px (ABO mass) / 512 px (material); noise strength sigma grid {0,0.150,0.255,0.420,0.671} (material without 0.671; IntPhys2 {0,0.255,0.671}); sigma>0 averages 4 noise seeds 1000-1003
- **Preprocessing:** white square letterbox (aspect kept), torchvision bilinear+antialias resize to S, x01*2-1; VAE posterior mean, (z-shift)*scale; 2x2 latent packing -> token grid S/16; text: empty prompt: CLIP-L pooled output + T5-XXL sequence (max_sequence_length 256); guidance=None, no CFG; timestep = sigma (diffusers multiplies by 1000), no resolution shift
- **Layers:** double-stream blocks D7,D13,D19 (image stream) and single-stream blocks S13,S26,S38 (image tokens); layer and sigma selected on validation
- **Pooling:** object-mask coverage-weighted mean over the S/16 token grid (mass); cells with coverage>=0.5 (material)
- **Feature-extraction code:** mass_probe/features/flux_backbone.py; mass_probe/v2_fair/models/flux.py; mass_probe_scripts/v2_fair/00_extract.py
- **Wrapper / patch:** standard diffusers/transformers from_pretrained; wrapper mass_probe/features/flux_backbone.py (empty-prompt encoding, forward hooks, noising)
- **Third-party code:** diffusers==0.40.0; transformers==5.15.1; torch==2.6.0+cu124
- **Environment:** v2f_diffusion
- **Notes:** Weights came from the ModelScope mirror (branch master); the HF commit was not recorded at download time. The revision listed here identifies equivalent weights in the official repository. Text encoders encode the empty prompt once and are then released.

### MiniMax-H3 (`minimax_h3`)

- **Used in:** Appendix visual model table: object-property probing (ABO mass, ABO/PACO material incl. full PACO run); Genesis physics videos
- **Weight files:** transformer/diffusion_pytorch_model-00001-of-00014.safetensors;transformer/diffusion_pytorch_model-00002-of-00014.safetensors;transformer/diffusion_pytorch_model-00003-of-00014.safetensors;transformer/diffusion_pytorch_model-00004-of-00014.safetensors;transformer/diffusion_pytorch_model-00005-of-00014.safetensors;transformer/diffusion_pytorch_model-00006-of-00014.safetensors;transformer/diffusion_pytorch_model-00007-of-00014.safetensors;transformer/diffusion_pytorch_model-00008-of-00014.safetensors;transformer/diffusion_pytorch_model-00009-of-00014.safetensors;transformer/diffusion_pytorch_model-00010-of-00014.safetensors;transformer/diffusion_pytorch_model-00011-of-00014.safetensors;transformer/diffusion_pytorch_model-00012-of-00014.safetensors;transformer/diffusion_pytorch_model-00013-of-00014.safetensors;transformer/diffusion_pytorch_model-00014-of-00014.safetensors;vae/diffusion_pytorch_model-00001-of-00003.safetensors;vae/diffusion_pytorch_model-00002-of-00003.safetensors;vae/diffusion_pytorch_model-00003-of-00003.safetensors
- **Sizes (bytes):** 4825958704;4702158032;4933368192;4567069608;4702158080;4933368232;4567069608;4702158080;4933368232;4567069608;4702158080;4933368232;4567069608;4644161920;5061033024;4955986528;398539336
- **Dtype:** transformer bf16 (diffusers keeps some modules fp32), no autocast; VAE fp32 (decoder dropped after load)
- **Input:** single image as T=1 key frame, 256 px (ABO mass) / 512 px (material, PACO); videos: 33 frames padded to 39 (17n+5) by repeating the last frame, padding-only latents removed; noise strength sigma grid {0,0.150,0.255,0.420,0.671} (material without 0.671; IntPhys2 {0,0.255,0.671}); sigma>0 averages 4 noise seeds 1000-1003
- **Preprocessing:** pixels normalised with ImageNet mean/std; VAE posterior mean, per-channel (z-latents_mean)/latents_std; patch (1,2,2) -> token grid S/32; empty prompt -> 0 text rows (official tokenizer gives 0 tokens); text encoder (Qwen3-VL) is NOT loaded; token_refiner skipped (identity on empty text); audio rows = fixed randn (CPU generator seed 7001, shared by all samples/sigmas/seeds), audio timestep t_a=0 (pure noise); 2 channels x round(T/24*40) rows; video rows t = 1 - sigma (t=1 clean), unscaled, no shift
- **Layers:** transformer blocks L10,L20,L30,L40,L50 (single-frame property runs); all 50 blocks stored for Genesis and the full PACO run; video tokens only
- **Pooling:** object-mask coverage-weighted mean over the S/32 token grid (mass); cells with coverage>=0.5, fallback to max-coverage cell (material)
- **Feature-extraction code:** mass_probe_scripts/h3_ltx25/h3/h3_core.py; mass_probe/v2_fair/models/minimax_h3.py; paper_runs_20261112_full_paco/h3/bin/run_b1_fb.py
- **Wrapper / patch:** no weight conversion; wrapper mass_probe_scripts/h3_ltx25/h3/h3_core.py (H3Encoder: packed [text\|audio\|video] layout via diffusers modular_pipelines.minimax_h3 helpers, token_refiner replaced by identity for 0 text rows, fixed audio noise rows, video-token hooks; optional AdaLN precompute numerically identical); v2_fair wrapper mass_probe/v2_fair/models/minimax_h3.py
- **Third-party code:** diffusers==0.40.0 (pip; provides MiniMaxH3Transformer3DModel / AutoencoderKLMiniMaxH3 / modular_pipelines.minimax_h3); transformers==5.15.1; torch==2.6.0+cu124
- **Environment:** v2f_diffusion
- **Notes:** The Qwen3-VL text encoder is unused because the empty prompt supplies zero tokens. Genesis features use mass_probe_scripts/h3_ltx25/h3/run_genesis.py.

### LTX-2.5 (22B, video branch) (`ltx25_22b`)

- **Used in:** Appendix visual model table: object-property probing (ABO mass, ABO/PACO material incl. full PACO run); six-model analyses (Genesis, IntPhys2)
- **Weight files:** diffusion_models/ltx-2.5-22b-dev-transformer-bf16.safetensors;vae/ltx-2.5-video-vae-bf16.safetensors;ltx25_empty_prompt_ctx_bf16.pt (derived, shipped in model_loading/assets/)
- **Sizes (bytes):** 42018190584;1472223346;12594144
- **Dtype:** transformer bf16 weights + bf16 activations (no autocast); VAE encoder fp32
- **Input:** single image as T=1, 256 px (ABO mass) / 512 px (material, PACO; 16x16 grid); Genesis 33 frames at 384 px -> 5 latent frames on 12x12; IntPhys2 65 frames; noise strength sigma grid {0,0.150,0.255,0.420,0.671} (material without 0.671; IntPhys2 {0,0.255,0.671}); sigma>0 averages 4 noise seeds 1000-1003
- **Preprocessing:** x01 -> (x-0.5)/0.5; LTX VideoEncoder (per-channel normalised posterior mean), 8x time / 32x space; patch 1 -> token grid S/32; empty prompt context precomputed (see empty_prompt_context_source); no CFG; audio=None (video-only build); sigma (model multiplies by 1000), no shift; RoPE fps 24 for single frames (Genesis 32)
- **Layers:** video-stream blocks L10,L19,L29,L38,L48 (single-frame property runs); all 48 blocks stored for Genesis, IntPhys2 and the full PACO run
- **Pooling:** object-mask coverage-weighted mean over the S/32 token grid (mass); cells with coverage>=0.5, fallback to max-coverage cell (material)
- **Feature-extraction code:** mass_probe_scripts/h3_ltx25/ltx/ltx25_core.py; mass_probe/v2_fair/models/ltx25.py; paper_runs_20261112_full_paco/ltx/code/ltxfb_v2f.py; release_generative_models/paper_runs_20261107_fill/code/genesis_new_shape/extract/run_ltx_genesis_T.py
- **Wrapper / patch:** official ltx_core loaders (SingleGPUModelBuilder + LTXVideoOnlyModelConfigurator + LTXV_MODEL_COMFY_RENAMING_MAP; VideoEncoderConfigurator + VAE_ENCODER_COMFY_KEYS_FILTER); audio/AV weights skipped by strict=False; wrapper mass_probe_scripts/h3_ltx25/ltx/ltx25_core.py (LTXVideoCore); empty-prompt context computed once by ltx25_core.compute_empty_prompt_ctx -> mass_probe_scripts/h3_ltx25/ltx/empty_prompt_ctx_bf16.pt
- **Third-party code:** https://github.com/Lightricks/LTX-2 @ be6d6d0a69d11a0a399c462ed92606692e5f8697 (pip packages ltx-core==1.4.2, ltx-pipelines==1.4.2 installed from that commit; local clone cache/src/LTX-2 at the same commit); torch==2.11.0+cu130; transformers==5.14.1
- **Environment:** ltx25_probe
- **Notes:** Gemma-4-12B was loaded once to compute the cached empty-prompt context using ltx_pipelines.utils.blocks.PromptEncoder at LTX-2 commit be6d6d0. The released model_loading/assets/ltx25_empty_prompt_ctx_bf16.pt retains the original tensors and replaces local paths in metadata with Hub locators. Feature extraction uses this context without loading the text encoder. The unused ltx-2.5-video-vae-conv-bf16.safetensors copy has the same encoder.

### WoW-1-Wan-1.3B (`wow_1p3b`)

- **Used in:** Appendix visual model table: object-property probing (ABO mass, ABO/PACO material); Genesis physics videos
- **Weight files:** converted/wow_1p3b_2m_ptdit_diffusers/transformer/diffusion_pytorch_model.safetensors;Wan2.1-T2V-1.3B-Diffusers/vae/diffusion_pytorch_model.safetensors;Wan2.1-T2V-1.3B-Diffusers/text_encoder/model-00001-of-00005.safetensors;Wan2.1-T2V-1.3B-Diffusers/text_encoder/model-00002-of-00005.safetensors;Wan2.1-T2V-1.3B-Diffusers/text_encoder/model-00003-of-00005.safetensors;Wan2.1-T2V-1.3B-Diffusers/text_encoder/model-00004-of-00005.safetensors;Wan2.1-T2V-1.3B-Diffusers/text_encoder/model-00005-of-00005.safetensors
- **Sizes (bytes):** 2838323488;507591892;4972389712;4899225672;4966309504;4999880704;2885866152
- **Dtype:** transformer bf16 + bf16 autocast; Wan VAE fp32; umT5 bf16
- **Input:** single image T=1, 256 px (ABO mass) / 512 px (material); Genesis videos 384 px; noise strength sigma grid {0,0.150,0.255,0.420,0.671} (material without 0.671; IntPhys2 {0,0.255,0.671}); sigma>0 averages 4 noise seeds 1000-1003
- **Preprocessing:** white square letterbox, resize to S, x01*2-1; Wan2.1 causal VAE posterior mean, per-channel (z-mean)/std; patch (1,2,2) -> token grid S/16; transformer input = cat([x_sigma (16), y (20)]); y = cat([mask 0 (4 ch), padding latent (16 ch)]); padding latent = last latent frame of the VAE encoding of an all-zero clip in [-1,1] (mid-gray), 81 frames, image independent; empty umT5 prompt (512), no CFG; 1000*sigma, no flow shift
- **Layers:** blocks L6,L12,L18,L24,L30 (single-frame property runs); Genesis run per its config
- **Pooling:** object-mask coverage-weighted mean over the S/16 token grid (mass); cells with coverage>=0.5 (material)
- **Feature-extraction code:** mass_probe/features/wow_backbone.py; mass_probe/features/wan_backbone.py; mass_probe/v2_fair/models/wow.py; mass_probe_scripts/genesis/ew/wan_genesis.py
- **Wrapper / patch:** format conversion: mass_probe/features/wow_backbone.py prepare_converted_dir/convert_wan_official_to_diffusers renames the official-layout keys of hf:X-Humanoid/WoW-1-Wan-1.3B-2M@2a35e8dd:WoW_video_dit.pt to diffusers names (values and dtype unchanged), config = Wan2.1-T2V-1.3B transformer config with in_channels=36, out_channels=16; output converted/wow_1p3b_2m_ptdit_diffusers/transformer. Condition channels y built in wow_backbone (y_mode mask0).
- **Third-party code:** diffusers==0.40.0; transformers==5.15.1; torch==2.6.0+cu124; reference only (not imported): github.com/wow-world-model/wow-world-model @ 08b010597b69b5e1fde5f69ba44da85aff05bf62
- **Environment:** wow_probe
- **Notes:** Wan2.1 VAE and umT5 weights came from the ModelScope mirror of the official repository. The WoW repository's models_clip_*.pth and base Wan2.1-T2V-1.3B diffusion_pytorch_model.safetensors are unused. The code encodes an all-zero clip in [-1,1] space (mid-gray, matching Wan I2V padding), uses 81 frames and selects the last latent frame; the paper describes this conditioning as an all-black video.

### Cosmos-Predict2.5-2B (`cosmos25_2b`)

- **Used in:** Appendix visual model table: object-property probing (ABO mass, ABO/PACO material); Genesis physics videos; six-model analyses (Genesis, IntPhys2)
- **Weight files:** base/post-trained/81edfebe-bd6a-4039-8c1d-737df1a790bf_ema_bf16.pt;robot/action-cond/cr1_empty_string_text_embeddings.pt;Wan2.1-T2V-1.3B-Diffusers/vae/diffusion_pytorch_model.safetensors
- **Sizes (bytes):** 4118575006;102762305;507591892
- **Dtype:** transformer bf16 + bf16 autocast; Wan2.1 VAE fp32
- **Input:** single image T=1, 256 px (ABO mass) / 512 px (material); Genesis videos; IntPhys2 65 frames; noise strength sigma grid {0,0.150,0.255,0.420,0.671} (material without 0.671; IntPhys2 {0,0.255,0.671}); sigma>0 averages 4 noise seeds 1000-1003
- **Preprocessing:** white square letterbox, resize to S, x01*2-1; Wan2.1 VAE (tokenizer.pth is byte-identical; diffusers AutoencoderKLWan used) posterior mean, per-channel (z-mean)/std; patch (1,2,2) -> token grid S/16; Text2World: condition mask 0, padding mask 0, no conditioning frame; empty-prompt Cosmos-Reason1 embedding [1,512,100352] (precomputed file shipped with the checkpoint, projected inside the DiT); no CFG; sigma (native 1000*sigma x timestep_scale 0.001), no shift
- **Layers:** transformer blocks L4,L7,L14,L21,L28 (single-frame property runs); all 28 blocks stored for Genesis/IntPhys2
- **Pooling:** object-mask coverage-weighted mean over the S/16 token grid (mass); cells with coverage>=0.5 (material)
- **Feature-extraction code:** mass_probe/features/cosmos_backbone.py; mass_probe/v2_fair/models/cosmos.py; mass_probe_scripts/genesis/cosmos_genesis.py
- **Wrapper / patch:** native imaginaire checkpoint (net.* keys) renamed in memory with the key map of diffusers v0.40.0 scripts/convert_cosmos_to_diffusers.py (Cosmos-2.5 config Cosmos-2.5-Predict-Base-2B) and loaded with load_state_dict(strict=True) into CosmosTransformer3DModel; implemented in mass_probe/features/cosmos_backbone.py (convert_native_state_dict); no converted file written
- **Third-party code:** diffusers==0.40.0 (CosmosTransformer3DModel, AutoencoderKLWan; key map from its scripts/convert_cosmos_to_diffusers.py); transformers==5.15.1; torch==2.6.0+cu124; accelerate
- **Environment:** cosmos_probe
- **Notes:** Weights came from the ModelScope mirror (branch master); the HF commit was not recorded at download time. The revision listed here identifies equivalent weights in the official repository. Uses the post-trained checkpoint and its precomputed empty-string embedding. Cosmos-Reason1 is unused. Genesis/IntPhys2 features use mass_probe_scripts/genesis/cosmos_genesis.py with the same backbone and checkpoint.

## Audio encoders

| Model (paper) | Official entry | Checkpoint | Revision | License | Load check |
|---|---|---|---|---|---|
| BEATs | https://github.com/microsoft/unilm/tree/master/beats | BEATs_iter3_plus_AS2M.pt (BEATs iter3+, AudioSet-2M self-supervised, not fine-tuned) | unknown | see official entry | ok |
| Random BEATs | https://github.com/microsoft/unilm/tree/master/beats (same architecture as BEATs) | none (random initialization, torch.manual_seed(0) then BEATs(cfg)) | n/a | see official entry | ok |
| AudioMAE | gaunernst/vit_base_patch16_1024_128.audiomae_as2m | timm port of AudioMAE ViT-B/16 (AudioSet-2M self-supervised, not fine-tuned); upstream https://github.com/facebookresearch/AudioMAE | 86ef4d1348c011e4814bbf51f4acfb3094296532 | cc-by-4.0 (model card); config.json pretrained_cfg says cc-by-nc-4.0 | ok |
| AST | MIT/ast-finetuned-audioset-10-10-0.4593 | ASTForAudioClassification, AudioSet fine-tuned (10-10 stride, mAP 0.4593); upstream https://github.com/YuanGongND/ast | f826b80d28226b62986cc218e5cec390b1096902 | bsd-3-clause | ok |
| Whisper-large-v3 | openai/whisper-large-v3 | whisper-large-v3 (encoder only) | 06f233fe06e710322aca913c1bc4249a0d71fce1 | apache-2.0 | ok |
| Qwen2.5-Omni (audio) | Qwen/Qwen2.5-Omni-7B | Qwen2.5-Omni-7B thinker.audio_tower (Qwen2_5OmniAudioEncoder) only | ae9e1690543ffd5c0221dc27f79834d0294cba00 | apache-2.0 | ok |

### BEATs (`beats_iter3_plus_as2m`)

- **Used in:** Main text audio material summary (Sec. material from touch and sound); appendix tables tab:properties_audio (RealImpact material pairs, learned linear projections and other heads), tab:app_audio_material_classification (four-class material classification), tab:app_audio_distance_classification (distance bins); model list tab:app_audio_tactile_models
- **Weight files:** BEATs_iter3_plus_AS2M.pt
- **Sizes (bytes):** 361499833
- **Dtype:** float32
- **Input:** first 2 s of each RealImpact hit0 recording, resampled 48 kHz -> 16 kHz (32000 samples, mono float32); raw-amplitude (common gain 2.36e-4) and peak-normalized (peak 0.95) versions; padding mask all False
- **Preprocessing:** BEATs.preprocess: waveform x 2^15; torchaudio kaldi fbank 128 mel, 25 ms window, 10 ms shift; (f - 15.41663) / (2 x 6.55582); 198 frames -> 12 time x 8 freq patches
- **Layers:** 4,8,12 (layer k = output of transformer layer k; 0 = patch embedding)
- **Pooling:** mean: all 96 tokens; onset: first 24 tokens (time patches 0-2, <= 0.495 s)
- **Feature-extraction code:** release_audio_encoders/work/audio_encoder/src/ri_extract.py;release_audio_encoders/work/audio_encoder/src/common.py
- **Wrapper / patch:** none; all-layer forward re-implemented in src/common.py beats_all_layers (same steps as BEATs.extract_features, last layer checked equal)
- **Third-party code:** https://github.com/microsoft/unilm/tree/master/beats (BEATs.py, backbone.py, modules.py; commit unknown)
- **Environment:** audio_enc
- **Notes:** Uses BEATs iter3+ AS2M pre-trained weights. The official download is linked from microsoft/unilm; the experiment used an HF mirror whose repository ID was not recorded (download commit 082fb1849d55bef1ee52ee8d8910b3adc69d4bc8). The loader checks missing and unexpected state-dict keys. Features retain layers 0-12 with two pools in float16; the paper selects from layers 4, 8, 12.

### Random BEATs (`beats_random_init`)

- **Used in:** Main text audio material summary (Sec. material from touch and sound); appendix tables tab:properties_audio (RealImpact material pairs, learned linear projections and other heads), tab:app_audio_material_classification (four-class material classification), tab:app_audio_distance_classification (distance bins); model list tab:app_audio_tactile_models; random-weight baseline
- **Weight files:** none
- **Sizes (bytes):** n/a
- **Dtype:** float32
- **Input:** first 2 s of each RealImpact hit0 recording, resampled 48 kHz -> 16 kHz (32000 samples, mono float32); raw-amplitude (common gain 2.36e-4) and peak-normalized (peak 0.95) versions; padding mask all False
- **Preprocessing:** same as BEATs
- **Layers:** 4,8,12
- **Pooling:** same as BEATs (96 / 24 tokens)
- **Feature-extraction code:** release_audio_encoders/work/audio_encoder/src/ri_extract.py;release_audio_encoders/work/audio_encoder/src/common.py
- **Wrapper / patch:** none; common.load_beats(random_init=True, seed=0)
- **Third-party code:** https://github.com/microsoft/unilm/tree/master/beats (BEATs.py, backbone.py, modules.py; commit unknown)
- **Environment:** audio_enc
- **Notes:** No weights. The architecture config is read from the 'cfg' entry of BEATs_iter3_plus_AS2M.pt (model_root:release_audio_encoders/work/cache/hf/beats/Bencr/BEATs_iter3_plus_AS2M.pt); parameters come from torch.manual_seed(0) followed by BEATs(cfg) (PyTorch default initializers), so they depend on the torch version (2.6.0).

### AudioMAE (`audiomae_vitb16_as2m`)

- **Used in:** Main text audio material summary (Sec. material from touch and sound); appendix tables tab:properties_audio (RealImpact material pairs, learned linear projections and other heads), tab:app_audio_material_classification (four-class material classification), tab:app_audio_distance_classification (distance bins); model list tab:app_audio_tactile_models
- **Weight files:** model.safetensors
- **Sizes (bytes):** 342606472
- **Dtype:** float32
- **Input:** first 2 s of each RealImpact hit0 recording, resampled 48 kHz -> 16 kHz (32000 samples, mono float32); raw-amplitude (common gain 2.36e-4) and peak-normalized (peak 0.95) versions
- **Preprocessing:** float waveform (no 2^15 scaling); kaldi fbank 128 mel, 25 ms / 10 ms, htk_compat, hanning, dither 0; 198 valid frames zero-padded to 1024 frames; (f + 4.2677393) / (2 x 4.5689974); input (1, 1024, 128)
- **Layers:** 4,8,12 (layer k = output of block k, before final norm; 0 = after patch_embed + pos_embed)
- **Pooling:** cls token excluded; mean: valid time patches 0-11 x 8 freq = 96 tokens; onset: time patches 0-2 = 24 tokens
- **Feature-extraction code:** release_audio_encoders/work/audio_encoder/src/ri_extract_audiomae.py
- **Wrapper / patch:** none; timm.create_model('hf_hub:...', pretrained=True); per-block outputs taken by a manual loop over model.blocks; fbank batched re-implementation checked against torchaudio kaldi.fbank
- **Third-party code:** timm==1.0.30; torchaudio==2.6.0
- **Environment:** audio_enc
- **Notes:** timm loads model.safetensors (pytorch_model.bin is also present in the snapshot but not read). Revision = refs/main of the cache used by the re-extraction (downloaded 2026-10-25); the original runs recorded only the repo id, results reproduced exactly with this snapshot. License fields disagree between the model card and config.json; upstream AudioMAE weights are CC-BY-NC 4.0.

### AST (`ast_audioset_10_10_0_4593`)

- **Used in:** Main text audio material summary (Sec. material from touch and sound); appendix tables tab:properties_audio (RealImpact material pairs, learned linear projections and other heads), tab:app_audio_material_classification (four-class material classification), tab:app_audio_distance_classification (distance bins); model list tab:app_audio_tactile_models
- **Weight files:** model.safetensors
- **Sizes (bytes):** 346404948
- **Dtype:** float32
- **Input:** first 2 s of each RealImpact hit0 recording, resampled 48 kHz -> 16 kHz (32000 samples, mono float32); raw-amplitude (common gain 2.36e-4) and peak-normalized (peak 0.95) versions
- **Preprocessing:** ASTFeatureExtractor (same snapshot): kaldi fbank 128 mel, 25 ms / 10 ms, padded to 1024 frames, (f + 4.2677393) / (2 x 4.5689974); 198 valid frames
- **Layers:** 4,8,12 (hidden_states[k]; 12 is before the final layernorm)
- **Pooling:** cls and distillation tokens excluded; token order freq-outer (time patch = k mod 101); mean: valid time patches 0-18 x 12 freq = 228 tokens; onset: time patches 0-3 x 12 = 48 tokens
- **Feature-extraction code:** release_audio_encoders/work/audio_encoder/src/ri_extract_ast.py
- **Wrapper / patch:** none; ASTModel.from_pretrained (classification head dropped); cuDNN disabled on GPU (patch conv only)
- **Third-party code:** transformers==4.57.6
- **Environment:** audio_enc
- **Notes:** Loaded as ASTModel: the checkpoint's classifier.* keys (AudioSet head) are not used. transformers loads model.safetensors (pytorch_model.bin also present, not read). Revision = refs/main of the re-extraction cache; original runs recorded only the repo id, results reproduced exactly. attn_implementation sdpa, fp32, TF32 off.

### Whisper-large-v3 (`whisper_large_v3_encoder`)

- **Used in:** Main text audio material summary (Sec. material from touch and sound); appendix tables tab:properties_audio (RealImpact material pairs, learned linear projections and other heads), tab:app_audio_material_classification (four-class material classification), tab:app_audio_distance_classification (distance bins); model list tab:app_audio_tactile_models
- **Weight files:** model.safetensors
- **Sizes (bytes):** 3087130976
- **Dtype:** float32 (stored float16, upcast)
- **Input:** first 2 s of each RealImpact hit0 recording, resampled 48 kHz -> 16 kHz (32000 samples, mono float32); raw-amplitude (common gain 2.36e-4) and peak-normalized (peak 0.95) versions
- **Preprocessing:** WhisperFeatureExtractor default: zero-pad to 30 s, 128-bin log10 mel (n_fft 400, hop 160), 1e-10 floor, clip at max - 8, (x + 4) / 4; input (1, 128, 3000); 1500 encoder tokens, no attention mask
- **Layers:** 8,16,24,32 (layer k = output of encoder layer k; 32 is before encoder.layer_norm)
- **Pooling:** mean: tokens 0-99 (0-2 s); onset: tokens 0-24 (0-0.5 s)
- **Feature-extraction code:** release_audio_encoders/work/audio_encoder/src/ri_extract_whisper.py
- **Wrapper / patch:** none; WhisperModel.from_pretrained(torch_dtype=float32).encoder with forward hooks on encoder.layers
- **Third-party code:** transformers==4.57.6
- **Environment:** audio_enc
- **Notes:** Stored features use layers 0,4,...,32 (index i corresponds to layer 4i); paper candidates are 8,16,24,32.

### Qwen2.5-Omni (audio) (`qwen2_5_omni_7b_audio_encoder`)

- **Used in:** Main text audio material summary (Sec. material from touch and sound); appendix tables tab:properties_audio (RealImpact material pairs, learned linear projections and other heads), tab:app_audio_material_classification (four-class material classification), tab:app_audio_distance_classification (distance bins); model list tab:app_audio_tactile_models
- **Weight files:** model-00001-of-00005.safetensors
- **Sizes (bytes):** 4985055504
- **Dtype:** float32 (stored bfloat16, upcast)
- **Input:** first 2 s of each RealImpact hit0 recording, resampled 48 kHz -> 16 kHz (32000 samples, mono float32); raw-amplitude (common gain 2.36e-4) and peak-normalized (peak 0.95) versions
- **Preprocessing:** WhisperFeatureExtractor from the snapshot (Qwen2.5-Omni processor audio branch: padding=max_length, return_attention_mask); padded to 3 s instead of 300 s (first 200 frames bit-identical, checked); 128-bin log10 mel, n_fft 400, hop 160, clip max - 8, (x + 4) / 4; 200 frames selected by feature_attention_mask -> 100 encoder tokens
- **Layers:** 8,16,24,32 (layer k = output of encoder layer k; before avg_pooler, ln_post and proj)
- **Pooling:** mean: all 100 tokens; onset: first 25 tokens (0.5 s)
- **Feature-extraction code:** release_audio_encoders/work/audio_encoder/src/ri_extract_qwenomni.py
- **Wrapper / patch:** none; Qwen2_5OmniAudioEncoder built from config.thinker_config.audio_config; the 489 thinker.audio_tower.* keys are read from shard 1 with safetensors and loaded strict=True (language model not built)
- **Third-party code:** transformers==4.57.6; safetensors==0.8.0
- **Environment:** audio_enc
- **Notes:** Only shard 1 of 5 holds audio-tower keys (per model.safetensors.index.json); other shards were never downloaded. Revision pinned explicitly in the extraction code. Stored features use layers 0,4,...,32; paper uses 8,16,24,32.

## Tactile encoders and image/video controls on tactile inputs

| Model (paper) | Official entry | Checkpoint | Revision | License | Load check |
|---|---|---|---|---|---|
| SPARSH-DINO ViT-S | facebook/sparsh-dino-small | dino_vitsmall.safetensors | 1aa732e94c1dd58294d4553e139c4bbe90e1ba35 | cc-by-nc-4.0 | ok |
| SPARSH-DINO ViT-B | facebook/sparsh-dino-base | dino_vitbase.safetensors | 89e38eaade8eeedfa0f9c8857a76f57a2acd8206 | cc-by-nc-4.0 | ok |
| SPARSH-DINOv2 ViT-B | facebook/sparsh-dinov2-base | dinov2_vitbase.safetensors | d682d6ed7d27118db3d3bc4e9c28b86f61e777ec | cc-by-nc-4.0 | ok |
| SPARSH-MAE ViT-B | facebook/sparsh-mae-base | mae_vitbase.safetensors | 00f6ba33797d1a91d6021006310c1e07d483cd8d | cc-by-nc-4.0 | ok |
| SPARSH-IJEPA ViT-B | facebook/sparsh-ijepa-base | ijepa_vitbase.safetensors | 4f3316917b4ed60d79e8ae0e6be20accd90f39c4 | cc-by-nc-4.0 | ok |
| SPARSH-VJEPA ViT-B | facebook/sparsh-vjepa-base | vjepa_vitbase.safetensors | 8d5b22160577542076bf46c044cad4d4d054711e | cc-by-nc-4.0 | ok |
| TVL ViT-B | mlfu7/Touch-Vision-Language-Models | ckpt/tvl_enc/tvl_enc_vitb.pth | a15217849f965973afb36d00e844c019f5a85626 | see official entry | ok |
| UniTouch ViT-L/14 | chfeng/Touch-LLM | last_new.ckpt (touch branch) | f236b832e7ba21d85392ac151ebe057f3811d0db | mit (HF model card) | ok |
| AnyTouch ViT-L/14 | https://github.com/GeWu-Lab/AnyTouch (checkpoint: Google Drive file 1L4jGUjIHNBMzOiD33Rv0jxWYKHBORD1R) | checkpoint.pth | unknown | see official entry | ok |
| T3-Large | alanz-mit/FoundationTactile (HF dataset) | models/t3_large/encoders/digit.pth;models/t3_large/trunk.pth | e1a16123575eb26e789cf0129ced6f3ba081f2ed | mit (HF dataset card) | ok |
| Image DINOv2 ViT-B/14 | facebook/dinov2-base | model.safetensors | f9e44c814b77203eaa57a6bdbbd535f21ede1415 | see official entry | ok |
| Image MAE ViT-B/16 | facebook/vit-mae-base | model.safetensors | 25b184bea5538bf5c4c852c79d221195fdd2778d | apache-2.0 | ok |
| Image I-JEPA ViT-H/14 | facebook/ijepa_vith14_1k | model.safetensors | f157467ea509bc356ff9f61fd3c0d840eec5e04e | cc-by-nc-4.0 | ok |
| V-JEPA 1 ViT-L/16 | https://dl.fbaipublicfiles.com/jepa/vitl16/vitl16.pth.tar | vitl16.pth.tar (target_encoder) | Direct download without versioning. | cc-by-nc-4.0 (jepa repository LICENSE) | ok |
| Random SPARSH-DINO ViT-B | none (random initialisation) | none | n/a | n/a | ok |

### SPARSH-DINO ViT-S (`sparsh_dino_vits`)

- **Used in:** Appendix Table properties_tactile_full (cosine and projection readouts); Table app_audio_tactile_models
- **Weight files:** dino_vitsmall.safetensors
- **Sizes (bytes):** 87593104
- **Dtype:** float32 (inference in fp32, TF32 disabled)
- **Input:** current frame k and frame k-2; background-subtracted (D); tensor 1x6x224x224
- **Preprocessing:** background-subtracted current frame k and frame k-2 (clip((frame-bg)/255+0.5,0,1)), each rotated 90 deg clockwise to portrait 480x640, PIL Resize to 224x224 (antialias), ToTensor in [0,1], concatenated to 6 channels; no mean/std normalisation
- **Layers:** final
- **Pooling:** mean over 196 patch tokens (no CLS token); 384-d; press feature = mean over 5 uniformly spaced frames of the press
- **Feature-extraction code:** release_tactile_encoders/work/engine/extract.py
- **Wrapper / patch:** adapter release_tactile_encoders/work/src/touch_probe/encoders.py; load check model_loading/loaders/tactile.py
- **Third-party code:** https://github.com/facebookresearch/sparsh@fee6a05a97330eca014b59c71ac41596fe3974a7
- **Environment:** touch_probe
- **Notes:** Revision recorded in HF download metadata. Uses backbone-only safetensors and tactile_ssl vit_small(img_size=224, in_chans=6, sinusoidal positional embeddings, one register token), with strict loading. This configuration is supplementary to the main-text tactile table.

### SPARSH-DINO ViT-B (`sparsh_dino_vitb`)

- **Used in:** Appendix Table properties_tactile_full (cosine and projection readouts); Table app_audio_tactile_models
- **Weight files:** dino_vitbase.safetensors
- **Sizes (bytes):** 345040040
- **Dtype:** float32 (inference in fp32, TF32 disabled)
- **Input:** current frame k and frame k-2; background-subtracted (D); tensor 1x6x224x224
- **Preprocessing:** background-subtracted current frame k and frame k-2 (clip((frame-bg)/255+0.5,0,1)), each rotated 90 deg clockwise to portrait 480x640, PIL Resize to 224x224 (antialias), ToTensor in [0,1], concatenated to 6 channels; no mean/std normalisation
- **Layers:** final
- **Pooling:** mean over 196 patch tokens (no CLS token); 768-d; press feature = mean over 5 uniformly spaced frames of the press
- **Feature-extraction code:** release_tactile_encoders/work/engine/extract.py
- **Wrapper / patch:** adapter release_tactile_encoders/work/src/touch_probe/encoders.py; load check model_loading/loaders/tactile.py
- **Third-party code:** https://github.com/facebookresearch/sparsh@fee6a05a97330eca014b59c71ac41596fe3974a7
- **Environment:** touch_probe
- **Notes:** Revision recorded in HF download metadata. Uses tactile_ssl vit_base(img_size=224, in_chans=6, sinusoidal positional embeddings, one register token), with strict loading. This configuration is supplementary to the main-text tactile table.

### SPARSH-DINOv2 ViT-B (`sparsh_dinov2_vitb`)

- **Used in:** Table properties_tactile (tactile material readouts, main text); Appendix Table properties_tactile_full (cosine and projection readouts); Table app_audio_tactile_models
- **Weight files:** dinov2_vitbase.safetensors
- **Sizes (bytes):** 345043192
- **Dtype:** float32 (inference in fp32, TF32 disabled)
- **Input:** current frame k and frame k-2; background-subtracted (D); tensor 1x6x224x224
- **Preprocessing:** background-subtracted current frame k and frame k-2 (clip((frame-bg)/255+0.5,0,1)), each rotated 90 deg clockwise to portrait 480x640, PIL Resize to 224x224 (antialias), ToTensor in [0,1], concatenated to 6 channels; no mean/std normalisation
- **Layers:** final
- **Pooling:** mean over 196 patch tokens (no CLS token); 768-d; press feature = mean over 5 uniformly spaced frames of the press
- **Feature-extraction code:** release_tactile_encoders/work/engine/extract.py
- **Wrapper / patch:** registers an unused 'masktoken' parameter so the checkpoint loads strictly (official sparsh downloader uses strict=False and drops it); adapter release_tactile_encoders/work/src/touch_probe/encoders_sparsh_dinov2.py; load check model_loading/loaders/tactile.py
- **Third-party code:** https://github.com/facebookresearch/sparsh@fee6a05a97330eca014b59c71ac41596fe3974a7
- **Environment:** touch_probe
- **Notes:** Revision recorded at download. LayerScale initialization is 1e-5; patch size is 16 with one register token.

### SPARSH-MAE ViT-B (`sparsh_mae_vitb`)

- **Used in:** Table properties_tactile (tactile material readouts, main text); Appendix Table properties_tactile_full (cosine and projection readouts); Table app_audio_tactile_models
- **Weight files:** mae_vitbase.safetensors
- **Sizes (bytes):** 345036880
- **Dtype:** float32 (inference in fp32, TF32 disabled)
- **Input:** current frame k and frame k-2; background-subtracted (D); tensor 1x6x224x224
- **Preprocessing:** background-subtracted current frame k and frame k-2 (clip((frame-bg)/255+0.5,0,1)), each rotated 90 deg clockwise to portrait 480x640, PIL Resize to 224x224 (antialias), ToTensor in [0,1], concatenated to 6 channels; no mean/std normalisation
- **Layers:** final
- **Pooling:** mean over 196 patch tokens (no CLS token); 768-d; press feature = mean over 5 uniformly spaced frames of the press
- **Feature-extraction code:** release_tactile_encoders/work/engine/extract.py
- **Wrapper / patch:** adapter release_tactile_encoders/work/src/touch_probe/encoders_sparsh_mae.py; load check model_loading/loaders/tactile.py
- **Third-party code:** https://github.com/facebookresearch/sparsh@fee6a05a97330eca014b59c71ac41596fe3974a7
- **Environment:** touch_probe
- **Notes:** Revision recorded at download. Checkpoint keys specify num_register_tokens=0 and include LayerScale.

### SPARSH-IJEPA ViT-B (`sparsh_ijepa_vitb`)

- **Used in:** Table properties_tactile (tactile material readouts, main text); Appendix Table properties_tactile_full (cosine and projection readouts); Table app_audio_tactile_models
- **Weight files:** ijepa_vitbase.safetensors
- **Sizes (bytes):** 345040040
- **Dtype:** float32 (inference in fp32, TF32 disabled)
- **Input:** current frame k and frame k-2; background-subtracted (D); tensor 1x6x224x224
- **Preprocessing:** background-subtracted current frame k and frame k-2 (clip((frame-bg)/255+0.5,0,1)), each rotated 90 deg clockwise to portrait 480x640, PIL Resize to 224x224 (antialias), ToTensor in [0,1], concatenated to 6 channels; no mean/std normalisation
- **Layers:** final
- **Pooling:** mean over 196 patch tokens (no CLS token); 768-d; press feature = mean over 5 uniformly spaced frames of the press
- **Feature-extraction code:** release_tactile_encoders/work/engine/extract.py
- **Wrapper / patch:** adapter release_tactile_encoders/work/src/touch_probe/encoders_sparsh_ijepa.py; load check model_loading/loaders/tactile.py
- **Third-party code:** https://github.com/facebookresearch/sparsh@fee6a05a97330eca014b59c71ac41596fe3974a7
- **Environment:** touch_probe
- **Notes:** Revision recorded at download. Uses the I-JEPA target encoder; its untrained register token is excluded.

### SPARSH-VJEPA ViT-B (`sparsh_vjepa_vitb`)

- **Used in:** Table properties_tactile (tactile material readouts, main text); Appendix Table properties_tactile_full (cosine and projection readouts); Table app_audio_tactile_models
- **Weight files:** vjepa_vitbase.safetensors
- **Sizes (bytes):** 345040040
- **Dtype:** float32 (inference in fp32, TF32 disabled)
- **Input:** clip [k, k-2, k-4, k-6] (clipped at frame 0), current frame first; background-subtracted (D); tensor 1x3x4x320x240
- **Preprocessing:** per frame: background subtraction (offset 0.5), rotate to portrait, PIL Resize((320,240), antialias), ToTensor in [0,1]; stacked to [3,4,320,240]
- **Layers:** final
- **Pooling:** mean over all 600 tubelet tokens (2x20x15); 768-d; press feature = mean over 5 uniformly spaced frames of the press
- **Feature-extraction code:** release_tactile_encoders/work/engine/extract.py
- **Wrapper / patch:** adapter release_tactile_encoders/work/src/touch_probe/encoders_sparsh_vjepa.py; load check model_loading/loaders/tactile.py
- **Third-party code:** https://github.com/facebookresearch/sparsh@fee6a05a97330eca014b59c71ac41596fe3974a7
- **Environment:** touch_probe
- **Notes:** Revision recorded at download. Uses four frames [k,k-2,k-4,k-6] at 320x240, following SPARSH digit_vjepa configuration; the untrained register token is excluded.

### TVL ViT-B (`tvl_vitb`)

- **Used in:** Table properties_tactile (tactile material readouts, main text); Appendix Table properties_tactile_full (cosine and projection readouts); Table app_audio_tactile_models
- **Weight files:** tvl_enc_vitb.pth
- **Sizes (bytes):** 1036856361
- **Dtype:** float32 (inference in fp32, TF32 disabled)
- **Input:** current frame only; raw frame (R) for the paper tables; background-subtracted and rotated variants were also extracted; tensor 1x3x224x224
- **Preprocessing:** TVL tacvis pipeline: zero-pad 640x480 frame to square, rotate +90 deg, Resize(224), ToTensor, Normalize(TVL tactile mean (0.29175,0.29713,0.29104), std (0.18764,0.19468,0.21872))
- **Layers:** final
- **Pooling:** timm forward_head(pre_logits=True) = fc_norm(mean of 196 patch tokens); 768-d; 768-d; press feature = mean over 5 uniformly spaced frames of the press
- **Feature-extraction code:** release_tactile_encoders/work/engine/extract.py
- **Wrapper / patch:** adapter release_tactile_encoders/work/src/touch_probe/encoders_tvl.py; load check model_loading/loaders/tactile.py
- **Third-party code:** https://github.com/Max-Fu/tvl@f489503d829be1eec1f800070cdbec02aede4246;timm==0.9.7
- **Environment:** touch_tvl
- **Notes:** Revision recorded at download. The HF model card was not cached; the code repository uses Apache-2.0. Paper tables use raw frames (R); background-subtracted and rotated inputs are additional variants. The feature is timm fc_norm applied to the patch-token mean, before the projection head.

### UniTouch ViT-L/14 (`unitouch_vitl14`)

- **Used in:** Table properties_tactile (tactile material readouts, main text); Appendix Table properties_tactile_full (cosine and projection readouts); Table app_audio_tactile_models
- **Weight files:** last_new.ckpt
- **Sizes (bytes):** 8462658340
- **Dtype:** float32 (inference in fp32, TF32 disabled)
- **Input:** current frame only; raw frame (R); tensor 1x3x224x224
- **Preprocessing:** official ImageBind load_and_transform_vision_data: PIL RGB -> Resize(224, bicubic) -> CenterCrop(224) -> ToTensor -> CLIP mean (0.48145466,0.4578275,0.40821073) std (0.26862954,0.26130258,0.27577711)
- **Layers:** final
- **Pooling:** mean over 256 patch tokens of the touch head LayerNorm applied to the trunk output (CLS excluded); 1024-d; press feature = mean over 5 uniformly spaced frames of the press
- **Feature-extraction code:** release_tactile_encoders/work/scripts/s2_extract_main.py
- **Wrapper / patch:** adapter release_tactile_encoders/work/src/touch_probe/encoders_unitouch.py; load check model_loading/loaders/tactile.py
- **Third-party code:** https://github.com/cfeng16/UniTouch@15511cc9cde376cc51178b81c8c3c79d2a08ad5e
- **Environment:** touch_anytouch
- **Notes:** Revision recorded in HF download metadata. Extraction uses the touch-only state dict derived from last_new.ckpt; the loading check rebuilds and compares its tensors. UniTouch has no repository LICENSE file; its ImageBind code uses CC-BY-NC-4.0. This configuration has no sensor token.

### AnyTouch ViT-L/14 (`anytouch_vitl14`)

- **Used in:** Table properties_tactile (tactile material readouts, main text); Appendix Table properties_tactile_full (cosine and projection readouts); Table app_audio_tactile_models
- **Weight files:** checkpoint.pth
- **Sizes (bytes):** 3057041568
- **Dtype:** float32 (inference in fp32, TF32 disabled)
- **Input:** current frame only, repeated 3 times along time for the shared Conv3d patch embedding; raw frame (R); tensor 1x3x224x224
- **Preprocessing:** official AnyTouch: PIL RGB -> Resize((224,224)) -> ToTensor -> ImageNet mean/std; DIGIT sensor token (index 1)
- **Layers:** final
- **Pooling:** touch_projection(last_hidden_state)[:, 6:].mean (CLS and 5 sensor tokens dropped); 768-d; 768-d; press feature = mean over 5 uniformly spaced frames of the press
- **Feature-extraction code:** release_tactile_encoders/work/scripts/s2_extract_main.py
- **Wrapper / patch:** adapter release_tactile_encoders/work/src/touch_probe/encoders_anytouch.py; load check model_loading/loaders/tactile.py
- **Third-party code:** https://github.com/GeWu-Lab/AnyTouch@9c43a1a6eb38d904fd767712eb9dcb2d98b8d56b
- **Environment:** touch_anytouch
- **Notes:** The official checkpoint is an unversioned Google Drive download linked from the AnyTouch README. Architecture configuration comes from CLIP-ViT-L-14-DataComp.XL-s13B-b90K/config.json; all encoder tensors come from checkpoint.pth. Feature dimension 768 is the touch projection output. Uses transformers==4.42.3; the code repository uses MIT.

### T3-Large (`t3_large`)

- **Used in:** Table properties_tactile (tactile material readouts, main text); Appendix Table properties_tactile_full (cosine and projection readouts); Table app_audio_tactile_models
- **Weight files:** digit.pth;trunk.pth
- **Sizes (bytes):** 306294418;453507058
- **Dtype:** float32 (inference in fp32, TF32 disabled)
- **Input:** current frame only; raw frame (R); tensor 1x3x224x224
- **Preprocessing:** official T3 eval transform: PIL RGB -> Resize(256, bilinear, antialias) -> CenterCrop(224) -> ToTensor -> Normalize(RCT mean, std); RCT mean/std computed label-free from 500 random RCT frames (seed 0)
- **Layers:** final
- **Pooling:** mean over 196 patch tokens (CLS excluded); 1024-d; press feature = mean over 5 uniformly spaced frames of the press
- **Feature-extraction code:** release_tactile_encoders/work/scripts/s2_extract_main.py
- **Wrapper / patch:** adapter release_tactile_encoders/work/src/touch_probe/encoders_t3.py; load check model_loading/loaders/tactile.py
- **Third-party code:** https://github.com/alanzjl/t3@341177f232df3b824a5246b0d1855cd9e4d2cf29;timm==1.0.30
- **Environment:** touch_probe
- **Notes:** Revision recorded in HF download metadata. The released DIGIT encoder has six Transformer blocks; eight attention heads follow the T3 paper. Stage-II pretraining used material labels from outside RCT. RCT normalization mean (0.43663,0.4476,0.43126) and std (0.20215,0.12071,0.09515) were computed from 500 random frames with seed 0.

### Image DINOv2 ViT-B/14 (`dinov2_vitb14_tactile`)

- **Used in:** Table properties_tactile (tactile material readouts, main text); Appendix Table properties_tactile_full (cosine and projection readouts); Table app_audio_tactile_models
- **Weight files:** model.safetensors
- **Sizes (bytes):** 346345912
- **Dtype:** float32 (inference in fp32, TF32 disabled)
- **Input:** current frame only; background-subtracted (D) for the paper tables; raw RGB variant also extracted; tensor 1x3x224x224
- **Preprocessing:** background subtraction (offset 0.5), rotate to portrait 480x640, then Resize((224,224), antialias) -> ToTensor -> ImageNet mean/std (0.485,0.456,0.406)/(0.229,0.224,0.225)
- **Layers:** final; extracted also blocks 3/6/9
- **Pooling:** mean over 256 patch tokens of last_hidden_state (CLS excluded; no register tokens); 768-d; press feature = mean over 5 uniformly spaced frames of the press
- **Feature-extraction code:** release_tactile_encoders/work/scripts/s2_extract_main.py
- **Wrapper / patch:** adapter release_tactile_encoders/work/src/touch_probe/encoders_s2_hf.py; load check model_loading/loaders/tactile.py
- **Third-party code:** transformers==5.17.0
- **Environment:** touch_probe
- **Notes:** Uses HF snapshot f9e44c81, selected in s2_registry.py. The model card was not cached. Register tokens are absent.

### Image MAE ViT-B/16 (`mae_vitb16_tactile`)

- **Used in:** Table properties_tactile (tactile material readouts, main text); Appendix Table properties_tactile_full (cosine and projection readouts); Table app_audio_tactile_models
- **Weight files:** model.safetensors
- **Sizes (bytes):** 447670680
- **Dtype:** float32 (inference in fp32, TF32 disabled)
- **Input:** current frame only; background-subtracted (D) for the paper tables; raw RGB variant also extracted; tensor 1x3x224x224
- **Preprocessing:** background subtraction (offset 0.5), rotate to portrait 480x640, then Resize((224,224), antialias) -> ToTensor -> ImageNet mean/std (0.485,0.456,0.406)/(0.229,0.224,0.225)
- **Layers:** final; extracted also blocks 3/6/9
- **Pooling:** mean over 196 patch tokens of last_hidden_state (CLS excluded); masking disabled (mask_ratio 0, identity noise order); 768-d; press feature = mean over 5 uniformly spaced frames of the press
- **Feature-extraction code:** release_tactile_encoders/work/scripts/s2_extract_main.py
- **Wrapper / patch:** adapter release_tactile_encoders/work/src/touch_probe/encoders_s2_hf.py; load check model_loading/loaders/tactile.py
- **Third-party code:** transformers==5.17.0
- **Environment:** touch_probe
- **Notes:** Downloaded with hf download --local-dir; revision from its download metadata (also in HF hub refs). transformers loads model.safetensors (pytorch_model.bin and tf_model.h5 in the same folder are not read). mask_ratio=0 with identity noise, so masking is disabled; decoder weights unused.

### Image I-JEPA ViT-H/14 (`ijepa_vith14_tactile`)

- **Used in:** Table properties_tactile (tactile material readouts, main text); Appendix Table properties_tactile_full (cosine and projection readouts); Table app_audio_tactile_models
- **Weight files:** model.safetensors
- **Sizes (bytes):** 2523108984
- **Dtype:** float32 (inference in fp32, TF32 disabled)
- **Input:** current frame only; background-subtracted (D) for the paper tables; raw RGB variant also extracted; tensor 1x3x224x224
- **Preprocessing:** background subtraction (offset 0.5), rotate to portrait 480x640, then Resize((224,224), antialias) -> ToTensor -> ImageNet mean/std (0.485,0.456,0.406)/(0.229,0.224,0.225)
- **Layers:** final; extracted also blocks 8/16/24
- **Pooling:** mean over 256 patch tokens of last_hidden_state (no CLS token); 1280-d; press feature = mean over 5 uniformly spaced frames of the press
- **Feature-extraction code:** release_tactile_encoders/work/scripts/s2_extract_main.py
- **Wrapper / patch:** adapter release_tactile_encoders/work/src/touch_probe/encoders_s2_hf.py; load check model_loading/loaders/tactile.py
- **Third-party code:** transformers==5.17.0
- **Environment:** touch_probe
- **Notes:** Downloaded with hf download --local-dir; revision from its download metadata. Only ViT-H/14 is released for I-JEPA, so scale differs from the ViT-B tactile models. Intermediate blocks 8/16/24 also extracted.

### V-JEPA 1 ViT-L/16 (`vjepa1_vitl16_tactile`)

- **Used in:** Table properties_tactile (tactile material readouts, main text); Appendix Table properties_tactile_full (cosine and projection readouts); Table app_audio_tactile_models
- **Weight files:** vitl16.pth.tar
- **Sizes (bytes):** 5143105394
- **Dtype:** float32 (inference in fp32, TF32 disabled)
- **Input:** current frame repeated 16 times -> [1,3,16,224,224]; background-subtracted (D) for the paper tables; raw RGB variant also extracted; tensor 1x3x224x224
- **Preprocessing:** background subtraction (offset 0.5), rotate to portrait 480x640, then Resize((224,224), antialias) -> ToTensor -> ImageNet mean/std (0.485,0.456,0.406)/(0.229,0.224,0.225); image repeated to 16 frames (official V-JEPA frozen image-eval protocol)
- **Layers:** final; extracted also blocks 6/12/18
- **Pooling:** mean over all 1568 tokens (8x14x14) of norm(block 24 output); 1024-d; press feature = mean over 5 uniformly spaced frames of the press
- **Feature-extraction code:** release_tactile_encoders/work/scripts/s2_extract_main.py
- **Wrapper / patch:** adapter release_tactile_encoders/work/src/touch_probe/encoders_vjepa1.py; load check model_loading/loaders/tactile.py
- **Third-party code:** https://github.com/facebookresearch/jepa@51c59d518fc63c08464af6de585f78ac0c7ed4d5
- **Environment:** touch_probe
- **Notes:** Uses the official V-JEPA 1 epoch-300 checkpoint from an unversioned direct URL. Built following jepa evals/image_classification_frozen with 16 frames, tubelet size 2 and uniform_power.

### Random SPARSH-DINO ViT-B (`random_sparsh_dino_vitb`)

- **Used in:** Table app_audio_tactile_models (tactile baselines; no result row found in the paper result tables)
- **Dtype:** float32 (inference in fp32, TF32 disabled)
- **Input:** same as SPARSH-DINO ViT-B: frames k and k-2, background-subtracted, tensor 1x6x224x224
- **Preprocessing:** background-subtracted current frame k and frame k-2 (clip((frame-bg)/255+0.5,0,1)), each rotated 90 deg clockwise to portrait 480x640, PIL Resize to 224x224 (antialias), ToTensor in [0,1], concatenated to 6 channels; no mean/std normalisation
- **Layers:** final
- **Pooling:** mean over 196 patch tokens; 768-d; press feature = mean over 5 uniformly spaced frames of the press
- **Feature-extraction code:** release_tactile_encoders/work/scripts/s2_extract_main.py
- **Wrapper / patch:** adapter release_tactile_encoders/work/src/touch_probe/encoders_randsparsh.py; load check model_loading/loaders/tactile.py
- **Third-party code:** https://github.com/facebookresearch/sparsh@fee6a05a97330eca014b59c71ac41596fe3974a7
- **Environment:** touch_probe
- **Notes:** Sets torch.manual_seed(0) before tactile_ssl vit_base(img_size=224, in_chans=6, sinusoidal positional embeddings, one register token). The saved initialization is loaded strictly; the loading check compares its tensors with a fresh seed-0 initialization.
