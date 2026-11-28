"""(Original non-English docstring omitted in the public release.)"""
from __future__ import annotations
import os

import argparse
from contextlib import contextmanager
import gc
import hashlib
import json
import subprocess
import sys
import time
from unittest.mock import patch
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

FRAMES, PREFIX, RESOLUTION, PATCH, TUBELET = 64, 32, 384, 16, 2
WSL_ROOT = Path((os.environ.get('DATA_ROOT', '<DATA_ROOT>') + '/original_projects/genesis_physics_probe_20260828'))
OFFICIAL_URL = 'https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitG_384.pt'
TEACHER_BYTES = 30238058912


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()


def clean_state(state):
    return {k.replace('module.', '').replace('backbone.', ''): v for k, v in state.items()}


@contextmanager
def empty_parameters():
    """(Original non-English docstring omitted in the public release.)"""
    register = torch.nn.Module.register_parameter
    def on_register(module, name, parameter):
        if parameter is not None:
            parameter = torch.nn.Parameter(parameter.to('meta'), requires_grad=parameter.requires_grad)
        register(module, name, parameter)
    with patch.object(torch.nn.Module, 'register_parameter', on_register):
        yield


def official_modules(repo):
    sys.path.insert(0, str(repo))
    from app.vjepa_2_1.models import vision_transformer, predictor
    return vision_transformer, predictor


def construct_encoder(repo, size='large'):
    module, _ = official_modules(repo)
    constructor = module.vit_large if size == 'large' else module.vit_gigantic_xformers
    return constructor(img_size=(384, 384), patch_size=16, num_frames=64,
                       tubelet_size=2, use_rope=True, use_sdpa=True,
                       use_silu=False, wide_silu=True, uniform_power=False,
                       img_temporal_dim_size=1, interpolate_rope=True,
                       modality_embedding=True, n_output_distillation=1)


def construct_predictor(repo):
    _, module = official_modules(repo)
    return module.vit_predictor(img_size=(384, 384), patch_size=16, num_frames=64,
        tubelet_size=2, embed_dim=1024, predictor_embed_dim=384, teacher_embed_dim=1664,
        depth=12, num_heads=12, use_mask_tokens=True, num_mask_tokens=8,
        n_output_distillation=1, return_all_tokens=True, use_rope=True, use_sdpa=True,
        uniform_power=False, use_silu=False, wide_silu=True, img_temporal_dim_size=1)


def load_models(repo, checkpoint, kind, device='cuda'):
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    with empty_parameters():
        encoder = construct_encoder(repo, 'large' if kind == 'student' else 'teacher')
        predictor = construct_predictor(repo) if kind == 'student' else None
    key = 'ema_encoder' if kind == 'student' else 'target_encoder'
    encoder.load_state_dict(clean_state(payload[key]), strict=True, assign=True)
    encoder.eval().requires_grad_(False).to(device=device, dtype=torch.bfloat16)
    if predictor is not None:
        predictor.load_state_dict(clean_state(payload['predictor']), strict=True, assign=True)
        predictor.eval().requires_grad_(False).to(device=device, dtype=torch.bfloat16)
    del payload
    gc.collect()
    return encoder, predictor


def make_masks(prefix=PREFIX, frames=FRAMES, resolution=RESOLUTION, mode='ordered', device='cpu'):
    """(Original non-English docstring omitted in the public release.)"""
    if prefix % TUBELET or frames % TUBELET or not 0 < prefix < frames:
        raise ValueError('历史边界必须落在两帧 tubelet 的边界上')
    spatial = (resolution // PATCH) ** 2
    start = (prefix - TUBELET) // TUBELET * spatial if mode == 'terminal' else 0
    context = torch.arange(start, prefix // TUBELET * spatial, device=device)[None]
    future = torch.arange(prefix // TUBELET * spatial, frames // TUBELET * spatial, device=device)[None]
    if context.max() >= future.min():
        raise AssertionError('历史和未来 token 交叠')
    return context, future


def normalize_rgb(rgb, device):
    value = torch.from_numpy(np.ascontiguousarray(rgb)).permute(3, 0, 1, 2)[None].to(device, torch.float32) / 255
    mean = torch.tensor([.485, .456, .406], device=device)[None, :, None, None, None]
    std = torch.tensor([.229, .224, .225], device=device)[None, :, None, None, None]
    return (value - mean) / std


def context_rgb(rgb, mode='ordered', seed=910):
    """(Original non-English docstring omitted in the public release.)"""
    result = np.zeros_like(rgb)
    history = rgb[:PREFIX].copy()
    if mode == 'repeat_first':
        history[:] = history[0]
    elif mode == 'repeat_last':
        history[:] = history[-1]
    elif mode == 'repeat_terminal':
        history = np.tile(history[-TUBELET:], (PREFIX // TUBELET, 1, 1, 1))
    elif mode == 'shuffle':
        order = np.random.default_rng(seed).permutation(PREFIX // TUBELET)
        history = history.reshape(PREFIX // TUBELET, TUBELET, *history.shape[1:])[order].reshape(history.shape)
    elif mode not in ('ordered', 'terminal'):
        raise ValueError(mode)
    result[:PREFIX] = history
    return result


@torch.inference_mode()
def predict_prefix(encoder, predictor, rgb, mode='ordered', raw_mask_audit=False):
    """(Original non-English docstring omitted in the public release.)"""
    device = next(encoder.parameters()).device
    convolution = encoder.patch_embed.proj
    assert tuple(convolution.kernel_size) == tuple(convolution.stride) == (2, 16, 16)
    visible, future = make_masks(mode=mode, device=device)
    x = normalize_rgb(rgb if raw_mask_audit else context_rgb(rgb, mode), device)
    first_block_tokens = []
    handle = encoder.blocks[0].register_forward_pre_hook(lambda _m, args: first_block_tokens.append(args[0].shape[1]))
    try:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = encoder(x, masks=[visible])
            predicted, _ = predictor(z, [visible], [future], mask_index=1)
    finally:
        handle.remove()
    assert first_block_tokens == [visible.shape[1]], first_block_tokens
    assert predicted.shape == (1, future.shape[1], 1664), predicted.shape
    return predicted.detach().cpu(), {'first_block_tokens': first_block_tokens[0],
        'context_tokens': visible.shape[1], 'future_tokens': future.shape[1],
        'context_feature_dim': z.shape[-1], 'prediction_dim': predicted.shape[-1],
        'patch_kernel': list(convolution.kernel_size), 'patch_stride': list(convolution.stride)}


@torch.inference_mode()
def teacher_future(teacher, rgb, target_context='full_clip'):
    """(Original non-English docstring omitted in the public release.)"""
    device = next(teacher.parameters()).device
    if target_context == 'neutral_history':
        rgb = rgb.copy()
        rgb[:PREFIX] = 0
    x = normalize_rgb(rgb, device)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        features = teacher(x)
    features = F.layer_norm(features.float(), (1664,))
    _, future = make_masks(device=device)
    return features[:, future[0]].cpu()


def future_union_weights(mask_a, mask_b):
    """(Original non-English docstring omitted in the public release.)"""
    union = np.logical_or(mask_a, mask_b).astype(np.float32)
    pooled = F.avg_pool3d(torch.from_numpy(union)[None, None], (2, 16, 16), (2, 16, 16)).flatten()
    return pooled[PREFIX // TUBELET * (RESOLUTION // PATCH) ** 2:]


def score_tokens(pred, target, weights):
    if pred.shape != target.shape or pred.shape[-1] != 1664:
        raise ValueError(f'必须在相同 teacher 空间评分，实际 {pred.shape}, {target.shape}')
    mae = (pred.float() - target.float()).abs().mean(-1).flatten()
    cosine = 1 - F.cosine_similarity(pred.float(), target.float(), dim=-1).flatten()
    if weights.sum() <= 0:
        raise ValueError('目标联合评分区域为空')
    return {'global_l1': float(mae.mean()), 'object_union_l1': float((mae * weights).sum() / weights.sum()),
            'global_cosine': float(cosine.mean()), 'object_union_cosine': float((cosine * weights).sum() / weights.sum())}


def load_episode(index_path, row):
    if hasattr(row, 'full_video_path') and pd.notna(row.full_video_path):
        path = Path(row.full_video_path)
    elif hasattr(row, 'episode_dir') and pd.notna(row.episode_dir):
        path = Path(row.episode_dir) / 'full_video.npz'
    else:
        path = index_path.parent / 'episodes' / str(row.episode_id) / 'full_video.npz'
    with np.load(path, allow_pickle=False) as payload:
        rgb, mask = payload['rgb'], payload['target_mask']
    assert rgb.shape == (FRAMES, RESOLUTION, RESOLUTION, 3), rgb.shape
    assert rgb.dtype == np.uint8
    assert mask.shape == (FRAMES, RESOLUTION, RESOLUTION), mask.shape
    return rgb, mask


def selected_index(args):
    frame = pd.read_csv(args.index)
    needed = {'episode_id', 'trajectory_group_id', 'match_group', 'branch', 'camera_id', 'appearance_id', 'split'}
    if not needed.issubset(frame.columns):
        raise ValueError(f'缺少字段 {needed - set(frame.columns)}')
    if frame.groupby('trajectory_group_id').split.nunique().max() != 1 or frame.groupby('match_group').split.nunique().max() != 1:
        raise ValueError('同一轨迹或反事实组跨 split 泄漏')
    if 'trajectory_hash' in frame and frame.groupby('trajectory_hash').split.nunique().max() != 1:
        raise ValueError('状态轨迹哈希跨split重复，即使trajectory名称不同也不能接受')
    frame = frame[frame.split == args.split].copy()
    groups = sorted(frame.match_group.unique())
    if args.max_groups:
        groups = groups[:args.max_groups]
    frame = frame[frame.match_group.isin(groups)].sort_values(['match_group', 'camera_id', 'appearance_id', 'branch'])
    for _, group in frame.groupby(['match_group', 'camera_id', 'appearance_id']):
        if len(group) != 2 or set(group.branch) != {'weak', 'strong'}:
            raise ValueError('每个组/机位/外观必须恰有 weak 和 strong 两个候选')
    return frame


def verify_protocol(args, frame):
    path = args.out / 'run_protocol.json'
    if not path.exists():
        raise RuntimeError('缺少冻结运行清单，不能把未知来源的缓存当成本轮结果')
    protocol = json.loads(path.read_text(encoding='utf-8'))
    required = {'index_sha256': hashlib.sha256(args.index.read_bytes()).hexdigest(),
        'episode_ids': frame.episode_id.tolist(), 'split': args.split, 'modes': args.modes}
    for key, value in required.items():
        if protocol.get(key) != value:
            raise ValueError(f'运行清单不一致: {key}；请使用对应目录，不能复用不同样本/条件缓存')
    return protocol


def validate_score_bundle(data, modes, split):
    expected = {(h, f, m) for h in ('weak', 'strong') for f in ('weak', 'strong') for m in modes}
    observed = [(r['history_branch'], r['future_branch'], r['context_mode']) for r in data['scores']]
    if len(observed) != len(expected) or set(observed) != expected or data['split'] != split:
        raise ValueError('四组合/控制条件不完整、重复或split不匹配')
    for row in data['scores']:
        for metric in ('global_l1', 'object_union_l1', 'global_cosine', 'object_union_cosine'):
            if not np.isfinite(row[metric]):
                raise ValueError('发现非有限数值评分')


def checkpoint_audit(args):
    report = {'official_url': OFFICIAL_URL, 'teacher_expected_bytes': TEACHER_BYTES,
        'repo_commit': subprocess.check_output(['git', '-C', str(args.repo), 'rev-parse', 'HEAD'], text=True).strip(),
        'student_key': 'ema_encoder (official hub default)', 'teacher_key': 'target_encoder',
        'predictor_target': 'ViT-G final-layer 1664-dimensional per-token LayerNorm',
        'precision': 'bfloat16 inference, float32 scores', 'no_new_task_training': True,
        'teacher_context_warning': 'full-clip target features are contextualized by the observed history',
        'mask_index': 1, 'primary_score': 'global mean absolute error, raw predictor vs LN teacher',
        'matching_contract': '64 RGB frames at 384px; history[0:32], candidate[32:64]; strict tubelet boundary'}
    for kind, path in [('student', args.student), ('teacher', args.teacher)]:
        payload = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
        key = 'ema_encoder' if kind == 'student' else 'target_encoder'
        state = clean_state(payload[key])
        with empty_parameters():
            model = construct_encoder(args.repo, 'large' if kind == 'student' else 'teacher')
        model.load_state_dict(state, strict=True, assign=True)
        report[kind] = {'path': str(path), 'bytes': path.stat().st_size,
            'keys': list(payload), 'parameters': sum(p.numel() for p in model.parameters()),
            'layers': len(model.blocks), 'embed_dim': model.embed_dim, 'strict_load': True}
        if kind == 'student':
            with empty_parameters():
                predictor = construct_predictor(args.repo)
            predictor.load_state_dict(clean_state(payload['predictor']), strict=True, assign=True)
            report['student']['predictor_output'] = predictor.predictor_proj.out_features
            del predictor
        del payload, state, model
    write_json(args.out / 'checkpoint_audit.json', report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


def run_predictions(args):
    frame = selected_index(args)
    if (args.out / 'run_protocol.json').exists():
        verify_protocol(args, frame)
    write_json(args.out / 'run_protocol.json', {'index': str(args.index),
        'index_sha256': hashlib.sha256(args.index.read_bytes()).hexdigest(),
        'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'episode_ids': frame.episode_id.tolist(), 'split': args.split, 'max_groups': args.max_groups,
        'modes': args.modes, 'primary': 'full_clip/ordered/global_l1',
        'teacher_target_history_for_all_predictor_controls': 'unchanged original task history',
        'mask_index': 1, 'precision': 'bf16 predictions, fp32 metric'})
    encoder, predictor = load_models(args.repo, args.student, 'student')
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    cache = args.out / 'predictions'
    cache.mkdir(parents=True, exist_ok=True)
    for number, row in enumerate(frame.itertuples(index=False), 1):
        rgb, _ = load_episode(args.index, row)
        for mode in args.modes:
            path = cache / f'{row.episode_id}__{mode}.pt'
            if path.exists():
                continue
            predicted, audit = predict_prefix(encoder, predictor, rgb, mode)
            torch.save({'predicted': predicted, 'episode_id': row.episode_id, 'mode': mode,
                'sha256': tensor_hash(predicted), 'audit': audit}, path)
        if number == 1 and not (args.out / 'future_leakage_audit.json').exists():
            altered = rgb.copy()
            altered[PREFIX:] = np.random.default_rng(910).integers(0, 256, size=altered[PREFIX:].shape, dtype=np.uint8)
            original_p, metadata = predict_prefix(encoder, predictor, rgb, raw_mask_audit=True)
            altered_p, _ = predict_prefix(encoder, predictor, altered, raw_mask_audit=True)
            identical = torch.equal(original_p, altered_p)
            write_json(args.out / 'future_leakage_audit.json', {
                'episode_id': row.episode_id, 'raw_future_pixels_changed': True,
                'bitwise_identical_prediction': identical,
                'max_abs_difference': float((original_p.float() - altered_p.float()).abs().max()),
                'prediction_hash_original': tensor_hash(original_p), 'prediction_hash_changed': tensor_hash(altered_p),
                'production_api_also_zeros_future': True, **metadata})
            if not identical:
                raise AssertionError('更改隐藏未来影响了原生预测，停止评分')
        print(json.dumps({'stage': 'predict', 'done': number, 'total': len(frame), 'episode': row.episode_id,
            'elapsed_seconds': time.monotonic() - started}), flush=True)
    write_json(args.out / 'prediction_runtime.json', {'episodes': len(frame), 'modes': args.modes,
        'seconds': time.monotonic() - started, 'peak_gpu_bytes': torch.cuda.max_memory_allocated()})


def run_scores(args):
    frame = selected_index(args)
    verify_protocol(args, frame)
    teacher, _ = load_models(args.repo, args.teacher, 'teacher')
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    score_folder = args.out / 'scores'
    score_folder.mkdir(parents=True, exist_ok=True)
    combinations = list(frame.groupby(['match_group', 'camera_id', 'appearance_id'], sort=True))
    for number, (group_key, pair) in enumerate(combinations, 1):
        rows = {r.branch: r for r in pair.itertuples(index=False)}
        episodes = {b: load_episode(args.index, r) for b, r in rows.items()}
        weights = future_union_weights(episodes['weak'][1], episodes['strong'][1])
        for target_context in args.target_contexts:
            path = score_folder / ('__'.join(map(str, group_key)) + f'__{target_context}.json')
            if path.exists():
                cached = json.loads(path.read_text(encoding='utf-8'))
                validate_score_bundle(cached, args.modes, args.split)
                continue
            measurements = []
            neutral_targets = {}
            for history_branch in ('weak', 'strong'):
                prediction = {mode: torch.load(args.out / 'predictions' / f'{rows[history_branch].episode_id}__{mode}.pt',
                    weights_only=True, map_location='cpu')['predicted'] for mode in args.modes}
                for future_branch in ('weak', 'strong'):
                    if target_context == 'neutral_history' and future_branch in neutral_targets:
                        target = neutral_targets[future_branch]
                    else:
                        candidate = np.concatenate([episodes[history_branch][0][:PREFIX], episodes[future_branch][0][PREFIX:]], axis=0)
                        target = teacher_future(teacher, candidate, target_context)
                        if target_context == 'neutral_history':
                            neutral_targets[future_branch] = target
                    for mode in args.modes:
                        measurements.append({'history_branch': history_branch, 'future_branch': future_branch,
                            'context_mode': mode, **score_tokens(prediction[mode], target, weights)})
            write_json(path, {'match_group': group_key[0], 'camera_id': group_key[1], 'appearance_id': group_key[2],
                'target_context': target_context, 'split': args.split, 'scores': measurements})
        print(json.dumps({'stage': 'score', 'done': number, 'total': len(combinations),
            'elapsed_seconds': time.monotonic() - started}), flush=True)
    write_json(args.out / 'score_runtime.json', {'render_pairs': len(combinations),
        'target_contexts': args.target_contexts, 'seconds': time.monotonic() - started,
        'peak_gpu_bytes': torch.cuda.max_memory_allocated()})


def summarize(args):
    selected = selected_index(args)
    verify_protocol(args, selected)
    expected_files = {
        '__'.join(map(str, keys)) + f'__{context}.json'
        for keys, _ in selected.groupby(['match_group', 'camera_id', 'appearance_id'])
        for context in args.target_contexts
    }
    actual_files = {path.name for path in (args.out / 'scores').glob('*.json')}
    if expected_files != actual_files:
        raise ValueError(f'评分集合不完整或含额外缓存：缺少{len(expected_files-actual_files)}，额外{len(actual_files-expected_files)}')
    rows = []
    for path in sorted((args.out / 'scores').glob('*.json')):
        data = json.loads(path.read_text(encoding='utf-8'))
        validate_score_bundle(data, args.modes, args.split)
        for mode in sorted({row['context_mode'] for row in data['scores']}):
            scores = [s for s in data['scores'] if s['context_mode'] == mode]
            for metric in ('global_l1', 'object_union_l1', 'global_cosine', 'object_union_cosine'):
                margins = []
                for branch in ('weak', 'strong'):
                    correct = next(s[metric] for s in scores if s['history_branch'] == branch and s['future_branch'] == branch)
                    wrong = next(s[metric] for s in scores if s['history_branch'] == branch and s['future_branch'] != branch)
                    margins.append(wrong - correct)
                rows.append({k: data[k] for k in ('match_group', 'camera_id', 'appearance_id', 'target_context', 'split')} |
                    {'context_mode': mode, 'metric': metric, 'weak_margin': margins[0], 'strong_margin': margins[1],
                     'choice_accuracy': np.mean(np.asarray(margins) > 0), 'both_correct': float(all(m > 0 for m in margins))})
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError('没有已完成的评分，不能编造结论')
    frame.to_csv(args.out / 'pair_results.csv', index=False)
    summary = []
    for keys, table in frame.groupby(['target_context', 'context_mode', 'metric']):
        grouped = table.groupby('match_group')[['choice_accuracy', 'both_correct']].mean()
        rng = np.random.default_rng(910)
        boot = grouped.to_numpy()[rng.integers(len(grouped), size=(2000, len(grouped)))].mean(1)
        summary.append(dict(zip(('target_context', 'context_mode', 'metric'), keys)) |
            {'independent_match_groups': len(grouped), 'render_pairs': len(table),
             'choice_accuracy': float(grouped.choice_accuracy.mean()), 'both_correct': float(grouped.both_correct.mean()),
             'choice_ci95': np.quantile(boot[:, 0], [.025, .975]).tolist(),
             'both_ci95': np.quantile(boot[:, 1], [.025, .975]).tolist()})
    differences = []
    for (target_context, metric), table in frame.groupby(['target_context', 'metric']):
        for control in ('repeat_last', 'repeat_first'):
            grouped = table.groupby(['match_group', 'context_mode'])[['choice_accuracy', 'both_correct']].mean()
            if control not in grouped.index.get_level_values('context_mode'):
                continue
            diff = (grouped.xs('ordered', level='context_mode') - grouped.xs(control, level='context_mode')).to_numpy()
            rng = np.random.default_rng(910)
            boot = diff[rng.integers(len(diff), size=(2000, len(diff)))].mean(1)
            differences.append({'target_context': target_context, 'metric': metric, 'comparison': 'ordered-minus-'+control,
                'choice_delta': float(diff[:, 0].mean()), 'choice_delta_ci95': np.quantile(boot[:, 0], [.025,.975]).tolist(),
                'both_delta': float(diff[:, 1].mean()), 'both_delta_ci95': np.quantile(boot[:, 1], [.025,.975]).tolist()})
    invariance = []
    for keys, table in frame.groupby(['target_context', 'context_mode', 'metric']):
        stable, all_correct = [], []
        for _, group in table.groupby('match_group'):
            weak_ok, strong_ok = group.weak_margin.gt(0), group.strong_margin.gt(0)
            stable.append(weak_ok.nunique() == 1 and strong_ok.nunique() == 1)
            all_correct.append(bool(weak_ok.all() and strong_ok.all()))
        invariance.append(dict(zip(('target_context', 'context_mode', 'metric'), keys)) |
            {'same_choices_across_all_renders': float(np.mean(stable)),
             'both_correct_in_all_renders': float(np.mean(all_correct)), 'groups': len(stable)})
    write_json(args.out / 'summary.json', {'results': summary, 'paired_control_differences': differences,
        'cross_render_consistency': invariance,
        'primary': 'full_clip / ordered / global_l1; no layer or metric selection on test',
        'always_same_future_baseline': {'choice_accuracy': .5, 'both_correct': 0},
        'limitations': ['Full-clip teacher targets contextualized by history', 'Teacher is not Large encoder',
            'Object-union score uses oracle masks solely for loss; secondary analysis',
            'Prediction score preference is not video generation or proof of general physics understanding']})
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def audit_prediction_cache(args):
    """(Original non-English docstring omitted in the public release.)"""
    frame = selected_index(args)
    verify_protocol(args, frame)
    hashes = {}
    expected = {f'{row.episode_id}__{mode}.pt' for row in frame.itertuples() for mode in args.modes}
    actual = {p.name for p in (args.out / 'predictions').glob('*.pt')}
    if expected != actual:
        raise ValueError('未来token缓存数量或样本ID与冻结清单不符')
    for path in sorted((args.out / 'predictions').glob('*.pt')):
        cached = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
        predicted = cached['predicted']
        if predicted.shape != (1, 9216, 1664) or not torch.isfinite(predicted).all():
            raise ValueError(f'损坏/非有限token缓存: {path}')
        current_hash = tensor_hash(predicted)
        hashes[(cached['episode_id'], cached['mode'])] = current_hash
    identical_pairs = 0
    if 'repeat_last' in args.modes:
        for _, pair in frame.groupby(['match_group', 'camera_id', 'appearance_id']):
            group_hashes = {hashes[(row.episode_id, 'repeat_last')] for row in pair.itertuples()}
            if len(group_hashes) != 1:
                raise AssertionError('相同末帧图像的静态控制产生不同预测，需排查缓存/数值或输入')
            identical_pairs += 1
    write_json(args.out / 'prediction_cache_audit.json', {'status': 'passed',
        'expected_caches': len(expected), 'finite_correct_shape_hash_caches': len(hashes),
        'same_endpoint_static_prediction_identical_pairs': identical_pairs,
        'split': args.split, 'independent_match_groups': frame.match_group.nunique()})
    print(f'prediction cache audit passed: {len(hashes)} tensors, {identical_pairs} identical static pairs', flush=True)


def plot_results(args):
    """(Original non-English docstring omitted in the public release.)"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font = Path((os.environ.get('MODEL_ROOT', '<MODEL_ROOT>') + '/fonts/msyh.ttc'))
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus'] = False
    summary = json.loads((args.out / 'summary.json').read_text(encoding='utf-8'))
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), dpi=180)
    modes = ['ordered', 'repeat_last', 'repeat_first']
    labels = ['正常历史', '重复末帧', '重复首帧']
    colors = ['#287a95', '#b0b8be', '#d6a756']
    for column, context in enumerate(['full_clip', 'neutral_history']):
        records = [next(r for r in summary['results'] if r['target_context'] == context and r['context_mode'] == mode
                        and r['metric'] == 'global_l1') for mode in modes]
        for row, (metric, ci, title) in enumerate([('choice_accuracy','choice_ci95','单次选择正确率'),
                                                 ('both_correct','both_ci95','两种历史都选对')]):
            ax = axes[row, column]
            values = np.array([r[metric] * 100 for r in records])
            lower = values - np.array([r[ci][0] * 100 for r in records])
            upper = np.array([r[ci][1] * 100 for r in records]) - values
            ax.bar(labels, values, color=colors, yerr=np.stack([lower,upper]), capsize=4)
            for x, value in enumerate(values):
                ax.text(x, value + upper[x] + 1.3, f'{value:.2f}%', ha='center', fontsize=10)
            ax.set_ylim(0, 70 if row == 0 else 20)
            if row == 0:
                ax.axhline(50, color='#9d3341', ls='--', lw=1, label='固定候选基线50%')
                ax.legend(fontsize=8, loc='lower right', frameon=False)
            ax.set_ylabel(title+'（%）')
            ax.set_title(('完整候选视频目标' if column == 0 else '目标侧历史清零')+' · '+title, fontsize=11)
            ax.spines[['top','right']].set_visible(False)
            ax.grid(axis='y', alpha=.15)
            ax.set_axisbelow(True)
    fig.suptitle('V-JEPA 2.1-L 原生未来选择：正常历史未稳定优于静态输入', fontsize=14)
    fig.text(.5,.015,'预定主指标：全局token L1；24个独立配对组×4种渲染；误差线按配对组bootstrap 95%区间。\n'
             '固定选择同一未来：单题50%，两种历史都对0%；目标侧清零为上下文化敏感性分析。',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0,.065,1,.96))
    fig.savefig(args.out / 'native_controls.png', bbox_inches='tight')
    plt.close(fig)
    print(str(args.out / 'native_controls.png'), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['audit', 'predict', 'score', 'summarize', 'audit-cache', 'plot'], required=True)
    parser.add_argument('--repo', type=Path, default=WSL_ROOT / 'third_party/vjepa2')
    parser.add_argument('--student', type=Path, default=WSL_ROOT / 'models/vjepa2_1_vitl_dist_vitG_384.pt')
    parser.add_argument('--teacher', type=Path, default=WSL_ROOT / 'models/20260910_native/vjepa2_1_vitG_384.pt')
    parser.add_argument('--index', type=Path, default=WSL_ROOT / 'outputs/20260910/matched_native_data/index.csv')
    parser.add_argument('--out', type=Path, default=WSL_ROOT / 'outputs/20260910/native')
    parser.add_argument('--split', choices=['dev', 'test'], default='test')
    parser.add_argument('--max-groups', type=int, default=0)
    parser.add_argument('--modes', nargs='+', default=['ordered', 'repeat_last', 'repeat_first'],
        choices=['ordered', 'terminal', 'repeat_terminal', 'repeat_first', 'repeat_last', 'shuffle'])
    parser.add_argument('--target-contexts', nargs='+', default=['full_clip'], choices=['full_clip', 'neutral_history'])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    {'audit': checkpoint_audit, 'predict': run_predictions, 'score': run_scores,
     'summarize': summarize, 'audit-cache': audit_prediction_cache, 'plot': plot_results}[args.stage](args)


if __name__ == '__main__':
    main()
