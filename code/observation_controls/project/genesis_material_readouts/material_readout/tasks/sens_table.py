"""Atomically write the six-model cylinder drop-11 appendix after all SENS_DONE.

--input is a sensitivity root containing <model>/sensitivity.json and SENS_DONE.
--output defaults to the Chinese appendix CSV. Neither main results nor features
are modified. Only the Python standard library is required.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path
import os
import tempfile

T6 = Path(__file__).resolve().parents[2]
RESULTS = T6 / 'results/genesis_material'
MODELS = ('dinov3_vitl16', 'vjepa21_vitl', 'qwen3vl_8b_vis', 'ltx25_22b', 'vggt_1b', 'cosmos25_2b')
SEEDS = (91801, 91802, 91803)
DROP = [4, 6, 12, 15, 22, 23, 28, 38, 41, 43, 47]
DEFAULT_INPUT = RESULTS / 'sensitivity_cylinder_drop11'
DEFAULT_OUTPUT = RESULTS / 'cylinder_group_exclusions.csv'
COLUMNS = ['模型', '读出器', '设置', '主结果均值'] + [f'主结果_{s}' for s in SEEDS] + ['剔除后均值'] + [f'剔除后_{s}' for s in SEEDS] + [
    '差值', '对照（主头·仅保留组测试）'] + [f'对照_{s}' for s in SEEDS] + [
    '主公共层', '剔除后公共层'] + [f'测试条数_{s}' for s in SEEDS]


def _values(cell, key):
    values = cell[key]
    if len(values) != 3 or not all(isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v <= 1 for v in values):
        raise ValueError(f'Invalid three-seed balanced accuracies: {key}')
    return values


def build_rows(input_root):
    input_root = Path(input_root).resolve()
    rows = []
    mock_states = set()
    for model in MODELS:
        directory = input_root / model
        if not (directory / 'SENS_DONE').is_file() or (directory / 'SENS_FAIL').exists():
            raise ValueError(f'Sensitivity incomplete: {model}')
        result = json.loads((directory / 'sensitivity.json').read_text())
        if not result.get('ok') or result.get('self_check') or result.get('self_check_passed') is not True or result['model'] != model or result['cond'] != 'cylinder' or result['seeds'] != list(SEEDS):
            raise ValueError(f'Invalid sensitivity result: {model}')
        mock_states.add(bool(result.get('mock', False)))
        if not result.get('mock') and (result['excluded_groups'] != DROP or result['n_samples'] != 222):
            raise ValueError(f'Invalid retained sample/group count: {model}')
        cells = {(c['readout'], c['mode']): c for c in result['cells']}
        if len(cells) != len(result['cells']) or set(cells) != {(r, m) for r in ('mlp', 'ridge') for m in ('fixed', 'refit', 'control')}:
            raise ValueError(f'Incomplete/duplicate sensitivity cells: {model}')
        for reader in ('mlp', 'ridge'):
            control = cells[(reader, 'control')]
            control_values = _values(control, 'test_balanced_accuracy_per_seed')
            if abs(sum(control_values) / 3 - control['test_balanced_accuracy_mean3']) > 1e-12:
                raise ValueError('Control mean mismatch')
            for mode in ('fixed', 'refit'):
                cell = cells[(reader, mode)]
                before = _values(cell, 'main_test_balanced_accuracy_per_seed')
                after = _values(cell, 'test_balanced_accuracy_per_seed')
                before_mean, after_mean = sum(before) / 3, sum(after) / 3
                if abs(before_mean - cell['main_test_balanced_accuracy_mean3']) > 1e-12 or abs(after_mean - cell['test_balanced_accuracy_mean3']) > 1e-12:
                    raise ValueError('Sensitivity mean mismatch')
                if abs(after_mean - before_mean - cell['delta']) > 1e-12:
                    raise ValueError('Sensitivity delta mismatch')
                tests = cell['test_samples']
                if len(tests) != 3 or any(not isinstance(v, int) or v <= 0 for v in tests):
                    raise ValueError('Invalid test sample counts')
                if not result.get('mock') and tests != [54, 60, 42]:
                    raise ValueError('Production requires 54/60/42 test samples')
                if control['test_samples'] != tests:
                    raise ValueError('Control test count mismatch')
                row = dict(模型=model, 读出器='MLP' if reader == 'mlp' else 'ridge', 设置=mode.title(),
                           主结果均值=before_mean, 剔除后均值=after_mean, 主公共层=cell['main_common_layer'], 剔除后公共层=cell['common_layer'])
                row['差值'] = after_mean - before_mean
                row['对照（主头·仅保留组测试）'] = control['test_balanced_accuracy_mean3']
                for seed, old, new, cv, count in zip(SEEDS, before, after, control_values, tests):
                    row.update({f'主结果_{seed}': old, f'剔除后_{seed}': new, f'对照_{seed}': cv, f'测试条数_{seed}': count})
                rows.append(row)
    if len(rows) != 24 or len(mock_states) != 1:
        raise ValueError('Expected 24 cells from one consistent production/mock run')
    return rows, mock_states.pop()


def write_table(input_root=DEFAULT_INPUT, output=DEFAULT_OUTPUT):
    input_root, output = Path(input_root).resolve(), Path(output).resolve()
    rows, mock = build_rows(input_root)
    if mock and not (input_root.is_relative_to(T6 / 'M/mock') and output.is_relative_to(T6 / 'M/mock')):
        raise ValueError('Mock tables must remain under T6/M/mock')
    if not mock and input_root == DEFAULT_INPUT.resolve() and output != DEFAULT_OUTPUT.resolve() and not output.is_relative_to(T6 / 'M/mock'):
        raise ValueError('Production table output must be the appendix or an isolated smoke output')
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=COLUMNS)
    writer.writeheader()
    writer.writerows(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=output.name + '.', suffix='.tmp', dir=output.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8-sig', newline='') as stream:
            stream.write(buffer.getvalue())
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, output)
    finally:
        Path(temp_name).unlink(missing_ok=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=DEFAULT_INPUT)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    rows = write_table(args.input, args.output)
    print(json.dumps(dict(output=str(args.output.resolve()), cells=len(rows), robust=all(abs(r['差值']) <= .05 for r in rows)), ensure_ascii=False))


if __name__ == '__main__':
    main()
