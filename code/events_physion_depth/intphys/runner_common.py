"""Lightweight frozen-source and full completion checks; never imports torch."""
from pathlib import Path
import hashlib
import json
import re

ROOT = Path(__file__).resolve().parent
S0_ROWS = ('vjepa21_vitG', 'cosmos25_2b', 'dinov3_vitl16_frame', 'cosmos25_2b_policy')
HEADS = ('R0', 'R1', 'R2-LSE', 'R2b', 'R3')
def protocol_defaults(root=ROOT):
    import ast
    path = Path(root) / 'lib/mass_probe/intphys/readout_v3/pipeline.py'
    values = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ('DEFAULT_HEADS', 'DEFAULT_CONTROLS'):
                    values[target.id] = tuple(ast.literal_eval(node.value))
    return values['DEFAULT_HEADS'], values['DEFAULT_CONTROLS']


def validate_frozen(root=ROOT):
    root = Path(root)
    source = root / 'lib/mass_probe/intphys/readout_v3'
    manifest = root / 'diffusion_encoder/logs/intphys/T09/readout_v3_frozen_sha1.txt'
    lines = manifest.read_text().splitlines()
    if not lines or not re.fullmatch(r'# code_version v3:[0-9a-f]{40}', lines[0]):
        raise ValueError('invalid frozen v3 manifest header')
    expected = lines[0].split()[-1]
    entries = {}
    for line in lines[1:]:
        if not line.strip():
            continue
        match = re.fullmatch(r'([0-9a-f]{40})  (.+)', line)
        if not match:
            raise ValueError('invalid frozen SHA1 manifest entry')
        name = Path(match[2]).name
        if name in entries or not name.endswith('.py'):
            raise ValueError('duplicate/non-python frozen source entry')
        entries[name] = match[1]
    files = sorted(source.glob('*.py'))
    if set(entries) != {path.name for path in files} or not files:
        raise ValueError('frozen manifest must enumerate every v3 source file exactly once')
    digest = hashlib.sha1()
    for path in files:
        contents = path.read_bytes()
        if hashlib.sha1(contents).hexdigest() != entries[path.name]:
            raise ValueError(f'frozen source changed: {path.name}')
        digest.update(path.name.encode() + b'\0' + contents + b'\0')
    if expected != 'v3:' + digest.hexdigest():
        raise ValueError('frozen aggregate code_version mismatch')
    return expected


def completed(root, row, version, *, output=None):
    output = Path(output) if output is not None else Path(root) / 'diffusion_encoder/results/intphys_v3' / row
    try:
        metric = json.loads((output / 'metrics.json').read_text())
    except FileNotFoundError:
        return False
    if metric.get('status') != 'complete' or metric.get('code_version') != version or metric.get('row') != row:
        raise ValueError(f'{row}: existing metrics has incompatible status/version/row; refusing false completion')
    cfg = metric.get('config', {})
    heads, controls = protocol_defaults(root)
    if (tuple(cfg.get('heads', ())) != heads or tuple(cfg.get('controls', ())) != controls
            or cfg.get('seeds') != [0, 1, 2] or cfg.get('inner_seeds') != [0]
            or cfg.get('n_boot') != 2000 or cfg.get('max_epochs') != 200 or cfg.get('patience') != 20
            or cfg.get('sigma_diagnostics') is not True or cfg.get('require_ready') is not True):
        raise ValueError(f'{row}: completed metrics lacks full frozen protocol')
    return True
