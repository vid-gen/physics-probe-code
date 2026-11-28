"""特征落盘 / 加载 / 暂停恢复工具（计划 §1.5、§1.6、§7 U9）。

布局：FEATURE_ROOT/<model>/<group>/<episode_id>.npz
  group 是提取批次名（默认 'e0' = ordered 条件；E1/E2 在选中 σ 上补提的 static/terminal/shuffle/reverse 建议用 'e12'）。
  每个 npz 的键（§1.5）：{mode}_{target|global|delta} (Lσ,D) float32、{mode}_source_indices (int64)、
  episode_id、video_sha、prefix_frames、protocol_sha，另加 feature_axis（长度 Lσ 的字符串数组，见 make_axis）。
写入：先写 <name>.npz.tmp 再 os.replace；重新加载逐键校验后才替换。幂等：is_done() 为真则跳过。
protocol_sha = FEATURE_ROOT/<model>/feature_protocol_<group>.json 的 SHA256（write_protocol 写入，已存在则必须完全相同；
extract.py:103-111 同做法）。
"""
from __future__ import annotations

import json
import os
import re
import signal
import time
from pathlib import Path

import numpy as np

from .data import ROOT, file_sha

FEATURE_ROOT = ROOT / 'dinov3/core/features/genesis'
RESULT_ROOT = ROOT / 'dinov3/core/results/genesis_probe'
LOG_DIR = ROOT / 'diffusion_encoder/logs/genesis'
PID_DIR = LOG_DIR / 'pids'
SELECTED_SIGMA = LOG_DIR / 'selected_sigma.json'

SIGMA_GRID = {'t0': 0.0, 't150': 0.150, 't255': 0.255, 't420': 0.420, 't671': 0.671}
NOISE_SEEDS = (1000, 1001, 1002, 1003)
POOLS = ('target', 'global', 'delta')
_KEY = re.compile(r'^(ordered|static|terminal|shuffle|reverse)_(target|global|delta|source_indices)$')



def feature_key(task: str, mode: str) -> str:
    """与 readouts.py:46-48 相同：direction 用 delta，其余 target；mode='global' -> 'ordered_global'。"""
    pool = 'delta' if task == 'direction' else 'target'
    return 'ordered_global' if mode == 'global' else f'{mode}_{pool}'


def make_axis(layer_names: list[str], sigma_keys: list[str] | None = None) -> list[str]:
    """伪层轴名。σ 为外层、层为内层（index = s*L + l）：'t150/blocks.3'；无 σ 的编码器为 'blocks.3'。
    层名沿用先前轮次 blocks[i] 命名（U10），i 从 0 开始。run_feature 报告的 layer = index+1。"""
    if not sigma_keys:
        return list(layer_names)
    for s in sigma_keys:
        assert s in SIGMA_GRID, s
    return [f'{s}/{l}' for s in sigma_keys for l in layer_names]


def parse_axis(name: str) -> tuple[str | None, str]:
    return tuple(name.split('/', 1)) if '/' in name else (None, name)



def feature_dir(model: str, group: str = 'e0') -> Path:
    return FEATURE_ROOT / model / group


def episode_path(model: str, row: dict, group: str = 'e0') -> Path:
    return feature_dir(model, group) / f"{row['episode_id']}.npz"


def write_protocol(model: str, protocol: dict, group: str = 'e0') -> str:
    """写/核对特征协议文件，返回 protocol_sha。建议包含：model、checkpoint_sha、frames/layout、size、sigma_keys、
    noise_seeds、layers、dtype、pooling、time_groups、delta_split、script_sha 等。已存在则必须完全相同。"""
    path = FEATURE_ROOT / model / f'feature_protocol_{group}.json'
    proto = json.loads(json.dumps(protocol))
    if path.exists():
        old = json.loads(path.read_text(encoding='utf-8'))
        assert old == proto, f'{path} 已存在且内容不同：协议改变不得拼接旧特征（换 group 名或删除旧目录并记日志）'
    else:
        dump_json(path, proto)
    return file_sha(path)


def dump_json(path, obj):
    """原子写 JSON（common.py:16-19 同做法）。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, p)



def is_done(path, row: dict, protocol_sha: str, keys=None) -> bool:
    """幂等跳过判定：文件存在、episode_id / video_sha / protocol_sha 一致、所需键都在。"""
    path = Path(path)
    if not path.exists():
        return False
    try:
        with np.load(path, allow_pickle=False) as d:
            ok = (str(d['episode_id']) == row['episode_id'] and str(d['video_sha']) == row['video_sha']
                  and str(d['protocol_sha']) == protocol_sha)
            if ok and keys:
                ok = all(k in d.files for k in keys)
        return bool(ok)
    except Exception:
        return False


def save_episode(path, row: dict, arrays: dict, protocol_sha: str, feature_axis: list[str]):
    """arrays: {'ordered_target': (Lσ,D), ..., 'ordered_source_indices': (T,)}。全部校验后原子写入。"""
    path = Path(path)
    out = {}
    n_axis = len(feature_axis)
    for k, v in arrays.items():
        assert _KEY.match(k), f'非法键名 {k}（应为 {{mode}}_{{target|global|delta|source_indices}}）'
        v = np.asarray(v)
        if k.endswith('_source_indices'):
            out[k] = v.astype('int64')
        else:
            assert v.ndim == 2 and v.shape[0] == n_axis, f'{k} 形状 {v.shape} 与 feature_axis 长度 {n_axis} 不符'
            assert np.isfinite(v).all(), f'{k} 含非有限数'
            out[k] = v.astype('float32')
    modes = {k.rsplit('_', 1)[0] for k in out if not k.endswith('_source_indices')}
    for mode in modes:
        for p in POOLS:
            assert f'{mode}_{p}' in out, f'{mode} 缺 {mode}_{p}'
        assert f'{mode}_source_indices' in out, f'缺 {mode}_source_indices'
    out.update(episode_id=np.array(row['episode_id']), video_sha=np.array(row['video_sha']),
               prefix_frames=np.array(int(row['prefix_frames'])), protocol_sha=np.array(protocol_sha),
               feature_axis=np.array(feature_axis))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f:
        np.savez(f, **out)
        f.flush()
        os.fsync(f.fileno())
    with np.load(tmp, allow_pickle=False) as d:
        for k, v in out.items():
            assert np.array_equal(d[k], v), f'回读校验失败 {k}'
    os.replace(tmp, path)


def _find_group(model: str, row: dict, key: str, group: str | None):
    if group is not None:
        return group
    base = FEATURE_ROOT / model
    for g in sorted(p.name for p in base.iterdir() if p.is_dir()):
        f = base / g / f"{row['episode_id']}.npz"
        if f.exists():
            with np.load(f, allow_pickle=False) as d:
                if key in d.files:
                    return g
    raise FileNotFoundError(f'{model}: 找不到含 {key} 的特征（{row["episode_id"]}）')


def load_features(model: str, rows: list[dict], key: str, group: str | None = None,
                  protocol_sha: str | None = None, axis_filter=None):
    """加载一个任务的 (N,Lσ,D) float64（行序 = rows 顺序 = 清单原顺序），返回 (x, feature_axis)。

    key：如 feature_key(task,'ordered')、'ordered_global'、'static_target'；
    group：None 时自动在 FEATURE_ROOT/<model>/* 中找第一个含该键的批次目录；
    axis_filter：可选，callable(name)->bool 或 σ 键字符串（如 't150'），只保留匹配的伪层。
    逐条校验 episode_id / video_sha / prefix_frames /（给定时）protocol_sha、形状一致、有限。
    """
    group = _find_group(model, rows[0], key, group)
    values, axis = [], None
    for row in rows:
        with np.load(episode_path(model, row, group), allow_pickle=False) as d:
            assert str(d['episode_id']) == row['episode_id']
            assert int(d['prefix_frames']) == int(row['prefix_frames'])
            if protocol_sha is not None:
                assert str(d['protocol_sha']) == protocol_sha
            a = [str(s) for s in d['feature_axis']]
            if axis is None:
                axis = a
            assert a == axis, '同一任务内 feature_axis 不一致'
            v = d[key]
            assert v.shape[0] == len(axis) and np.isfinite(v).all()
            values.append(v)
    x = np.stack(values).astype('float64')
    if axis_filter is not None:
        f = (lambda n: parse_axis(n)[0] == axis_filter) if isinstance(axis_filter, str) else axis_filter
        keep = [i for i, n in enumerate(axis) if f(n)]
        assert keep, f'axis_filter {axis_filter} 没有匹配的伪层'
        x, axis = x[:, keep], [axis[i] for i in keep]
    return x, axis


def selected_sigma(model: str, task: str) -> str | None:
    """E0 读出后由共享管线写入 logs/genesis/selected_sigma.json：{model: {task: 't150', ...}}。无 σ 模型返回 None。"""
    if not SELECTED_SIGMA.exists():
        raise FileNotFoundError('selected_sigma.json 尚未生成（等 E0 读出）')
    return json.loads(SELECTED_SIGMA.read_text())[model].get(task)



class StopFlag:
    """捕获 SIGTERM/SIGINT：只置位，不打断当前 episode。循环里每条结束后检查 `if stop.requested: break`。"""

    def __init__(self):
        self.requested = False
        self.signal = None
        signal.signal(signal.SIGTERM, self._handle)
        signal.signal(signal.SIGINT, self._handle)

    def _handle(self, signum, _frame):
        self.requested, self.signal = True, signum
        print(f'[StopFlag] 收到信号 {signum}，完成当前 episode 后退出', flush=True)


def write_pid(executor: str, task: str) -> Path:
    """写 logs/genesis/pids/<E>_<task>.pid（内容：pid、启动时间、命令行）。"""
    PID_DIR.mkdir(parents=True, exist_ok=True)
    p = PID_DIR / f'{executor}_{task}.pid'
    cmd = Path(f'/proc/{os.getpid()}/cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
    p.write_text(f'{os.getpid()}\n{time.strftime("%Y-%m-%d %H:%M:%S")}\n{cmd}\n')
    return p


def progress(model: str, rows: list[dict], group: str, protocol_sha: str, keys=None) -> tuple[int, int]:
    """已完成 / 总数（用于日志里的 n/1332）。"""
    done = sum(is_done(episode_path(model, r, group), r, protocol_sha, keys) for r in rows)
    return done, len(rows)
