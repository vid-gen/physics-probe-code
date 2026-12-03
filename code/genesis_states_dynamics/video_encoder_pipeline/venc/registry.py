"""Static checkpoint registry (plan §1). Pure data: importable in any env without torch."""
from __future__ import annotations
import os

from pathlib import Path

ROOT = Path((os.environ.get('DATA_ROOT', '<DATA_ROOT>') + ''))
WEIGHTS = ROOT / 'cache' / 'venc_weights'
VENC_DIR = Path(__file__).resolve().parent
CO = ROOT / 'first_round'
VJEPA_REPO = CO / 'third_party' / 'vjepa2'
VJEPA_REPO_COMMIT = '204698b45b3712590f06245fbfba32d3be539812'
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _w(ckpt, f=''):
    return str(WEIGHTS / ckpt / f) if f else str(WEIGHTS / ckpt)


CKPTS: dict[str, dict] = {
    'vjepa2_vitl_256': dict(family='vjepa2_hf', n_layers=24, dim=1024, patch=16, tubelet=2, input_res=384,
                            native_frames=64, native_res=256, env='vjepa_probe', weights=_w('vjepa2_vitl_256'),
                            source='HF facebook/vjepa2-vitl-fpc64-256@b3c1679b7c34d3255ef3547f27c7b226aefab26f'),
    'vjepa2_vitg_256': dict(family='vjepa2_hf', n_layers=40, dim=1408, patch=16, tubelet=2, input_res=384,
                            native_frames=64, native_res=256, env='vjepa_probe', weights=_w('vjepa2_vitg_256'),
                            source='HF facebook/vjepa2-vitg-fpc64-256@875c192b7b704b87d1e1d99345769632dd5f739a'),
    'vjepa21_vitb': dict(family='vjepa21', n_layers=12, dim=768, patch=16, tubelet=2, input_res=384,
                         native_frames=64, native_res=384, env='vjepa_probe', arch='vit_base',
                         checkpoint_key='ema_encoder', weights=_w('vjepa21_vitb', 'vjepa2_1_vitb_dist_vitG_384.pt'),
                         source='https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt'),
    'vjepa21_vitl': dict(family='vjepa21', n_layers=24, dim=1024, patch=16, tubelet=2, input_res=384,
                         native_frames=64, native_res=384, env='vjepa_probe', arch='vit_large',
                         checkpoint_key='ema_encoder', weights=_w('vjepa21_vitl', 'vjepa2_1_vitl_dist_vitG_384.pt'),
                         source='https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt'),
    'vjepa21_vitg': dict(family='vjepa21', n_layers=40, dim=1408, patch=16, tubelet=2, input_res=384,
                         native_frames=64, native_res=384, env='vjepa_probe', arch='vit_giant_xformers',
                         checkpoint_key='target_encoder', weights=_w('vjepa21_vitg', 'vjepa2_1_vitg_384.pt'),
                         source='https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitg_384.pt'),
    'vjepa21_vitG': dict(family='vjepa21', n_layers=48, dim=1664, patch=16, tubelet=2, input_res=384,
                         native_frames=64, native_res=384, env='vjepa_probe', arch='vit_gigantic_xformers',
                         checkpoint_key='target_encoder', weights=_w('vjepa21_vitG', 'vjepa2_1_vitG_384.pt'),
                         source='https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitG_384.pt (local copy)',
                         old_row='vjepa21_vitG'),
    'videomaev2_g': dict(family='videomaev2', n_layers=40, dim=1408, patch=14, tubelet=2, input_res=392,
                         native_frames=16, native_res=224, env='vjepa_probe', arch='vit_giant_patch14_224',
                         weights=_w('videomaev2_g', 'mae-g/vit_g_hybrid_pt_1200e_k710_ft.pth'),
                         source='HF OpenGVLab/VideoMAE2@706cc172d65ebd4dedbee3f9c0183a93df9fa125 mae-g/vit_g_hybrid_pt_1200e_k710_ft.pth'),
    'videoprism_l': dict(family='videoprism', n_layers=28, dim=1024, patch=18, tubelet=1, input_res=396,
                         content_res=384, native_frames=8, native_res=288, env='videoprism_jax',
                         model_name='videoprism_public_v1_large', n_spatial=24, n_temporal=4,
                         weights=_w('videoprism_l', 'flax_large_f8r288_repeated.npz'),
                         source='HF google/videoprism-large-f8r288@8e5ab1916e7930896d38f67f4afb92642b316986'),
    'qwen3vl_8b_vis': dict(family='qwen3vl', n_layers=27, dim=1152, patch=16, tubelet=2, input_res=384,
                           native_frames=None, native_res=None, env='vjepa_probe', merge=2,
                           weights=_w('qwen3vl_8b_vis'),
                           source='HF Qwen/Qwen3-VL-8B-Instruct@0c351dd01ed87e9c1b53cbc748cba10e6187ff3b model.visual.*'),
}
CKPT_IDS = tuple(CKPTS)


def ckpt_env(ckpt_id: str) -> str:
    return CKPTS[ckpt_id]['env']
