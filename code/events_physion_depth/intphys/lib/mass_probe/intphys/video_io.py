"""video-generator-extractor cache-only video input and spatial pooling; no source decoding here."""
from __future__ import annotations

import hashlib
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(os.environ.get('PROJECT_ROOT', '.'))
FRAMES = ROOT / 'data/intphys_frames'
POOL_VERSION = 'time-spatial-mean_grid4-rowmajor_fp32-kmean-v1'


def surprise_metadata(row, description):
    """Native raw loss is unchanged; disclose the exact x0-MSE conversion."""
    if row == 'wanvae_latent':
        return {'surprise_parameterization': None, 'surprise_x0_mse_factors': []}
    cog = row == 'cogvideox_2b'
    factors = ([0.0] + [1.0-description['sigma_to_t'][s]['abar'] for s in ('t255','t671')]
               if cog else [0.0, 0.255**2, 0.671**2])
    return dict(surprise_parameterization='ddpm_v_prediction' if cog else 'flow_velocity',
                surprise_target='sqrt(abar)*epsilon-sqrt(1-abar)*x0' if cog else 'epsilon-x0',
                surprise_reduction='mean squared error over C,H,W per seed and latent frame',
                surprise_x0_mse_factors=factors,
                surprise_x0_mse_formula='(1-abar)*raw_v_mse' if cog else 'sigma^2*raw_velocity_mse',
                surprise_t0='zero placeholder, not measured; exclude from analysis')


def load_video(clip: dict, frames_dir: Path = FRAMES):
    """Return x01 [65,3,384,384], original source indices and sidecar metadata."""
    path = frames_dir / (clip['clip_id'] + '.npy')
    frames = np.load(path, allow_pickle=False)
    if frames.shape != (65, 384, 384, 3) or frames.dtype != np.uint8:
        raise ValueError(f'{path}: invalid cache {frames.shape} {frames.dtype}')
    expected = np.rint(np.linspace(0, int(clip['n_frames_src']) - 1, 65)).astype(int).tolist()
    sidecar = path.with_suffix('.json')
    info = json.loads(sidecar.read_text()) if sidecar.exists() else {}
    indices = info.get('source_indices', expected)
    if indices != expected:
        raise ValueError(f'{path}: source sampling disagrees with manifest')
    return torch.from_numpy(frames).permute(0, 3, 1, 2).float().div_(255), indices, info


def pool_time(z: torch.Tensor) -> torch.Tensor:
    """[T,H,W,D] -> [T,D], fp32 mean over space only."""
    if z.ndim != 4:
        raise ValueError(f'expected THWD, got {z.shape}')
    return z.float().mean(dim=(1, 2))


def pool_grid4(z: torch.Tensor) -> torch.Tensor:
    """[T,H,W,D] -> [T,16,D], nonoverlapping row-major 4×4 cells."""
    if z.ndim != 4:
        raise ValueError(f'expected THWD, got {z.shape}')
    t, h, w, d = z.shape
    if h % 4 or w % 4:
        raise ValueError(f'grid {h}x{w} must be divisible by four')
    return z.float().reshape(t, 4, h // 4, 4, w // 4, d).mean(dim=(2, 4)).reshape(t, 16, d)


def protocol(row, layers, sigmas):
    p = dict(row=row, layers=list(layers), sigmas=list(sigmas), sigma_values=[int(s[1:])/1000 for s in sigmas],
             latent_frames=17, **{"T'": 17}, resolution=[384, 384], input_frames=65,
             source_indices=list(range(65)), source_indices_domain='65-frame cache',
             source_sampling='rint(linspace(0,n_frames_src-1,65))',
             pooling_version=POOL_VERSION, noise_seeds=[1000,1001,1002,1003],
             surprise_reduction='mean squared error over C,H,W per latent frame',
             surprise_t0='zero placeholder, not measured', dtype='float16',
             adapter_version='T03-v1')
    digest = hashlib.sha1(json.dumps(p, sort_keys=True, separators=(',', ':')).encode()).hexdigest()[:12]
    return p, digest


def validate(arrays, layers, sigmas, dim, vae=False):
    expected = {'feat_global': ((len(layers), len(sigmas), 17, dim), np.float16),
                'feat_grid4': ((len(layers), len(sigmas), 17, 16, dim), np.float16)}
    if vae:
        expected['latent'] = ((17, 16, 48, 48), np.float16)
    else:
        expected['surprise'] = ((len(sigmas), 4, 17), np.float32)
    for key, (shape, dtype) in expected.items():
        a = arrays[key]
        if a.shape != shape or a.dtype != dtype or not np.isfinite(a).all():
            raise ValueError(f'{key}: expected {shape}/{dtype}, got {a.shape}/{a.dtype}; finite={np.isfinite(a).all()}')
    if not vae and (np.any(arrays['surprise'] < 0) or np.any(arrays['surprise'][0] != 0)):
        raise ValueError('invalid MSE or t0 placeholder')


def complete(path, digest, layers, sigmas, dim, vae=False):
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data['meta_json']))
            if meta['protocol_hash'] != digest:
                return False
            validate(data, layers, sigmas, dim, vae)
        return True
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return False


def atomic_save(path: Path, arrays, meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.npz.tmp')
    try:
        with tmp.open('wb') as f:
            np.savez(f, **arrays, meta_json=np.array(json.dumps(meta, sort_keys=True)))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
