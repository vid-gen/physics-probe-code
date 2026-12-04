#!/usr/bin/env python3
"""Recompute Table 18 and Figure 5 from bundled per-sample predictions on CPU.

The metric functions retain the released evaluation semantics. Results are written
to a separate directory; a failed comparison returns a nonzero exit status.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
from _observation_metrics import balanced_accuracy, r2

SEEDS = ('91801', '91802', '91803')
DEFAULT_DATA = Path(__file__).resolve().parent/'data'/'observation_controls'


def quantize(value, precision):
    text = str(Decimal(repr(float(value))).quantize(Decimal(precision), rounding=ROUND_HALF_UP))
    return text[1:] if text in ('-0.000', '-0.00') else text


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def calculate(data):
    provenance = json.loads((data/'provenance.json').read_text(encoding='utf-8'))
    for filename in provenance['files']:
        p = data/filename
        if Path(filename).name != filename or not p.is_file():
            raise ValueError(f'Missing or invalid input file: {filename}')
    groups = defaultdict(lambda: defaultdict(lambda: ([], [])))
    for filename, material in [('genesis_regression_predictions.csv.gz', False), ('genesis_material_predictions.csv.gz', True)]:
        with gzip.open(data/filename, 'rt', encoding='utf-8', newline='') as f:
            for row in csv.DictReader(f):
                if row['split'] != 'test':
                    continue
                seed = row['split_seed']
                if seed not in SEEDS:
                    raise ValueError(f'Unexpected split seed: {seed}')
                key = tuple(row[k] for k in ['model', 'target', 'condition', 'setting', 'readout'])
                truth, prediction = groups[key][seed]
                truth.append(int(row['truth_class']) if material else float(row['truth']))
                prediction.append(int(row['predicted_class']) if material else float(row['prediction']))
    values = {}
    for key, splits in groups.items():
        if set(splits) != set(SEEDS):
            raise ValueError(f'Missing split for {key}')
        scores = []
        for seed in SEEDS:
            y, pred = (np.asarray(a) for a in splits[seed])
            if not len(y) or not np.all(np.isfinite(y)) or not np.all(np.isfinite(pred)):
                raise ValueError(f'Empty or non-finite predictions for {key}/{seed}')
            value = balanced_accuracy(y, pred, 6) if key[1] == 'material' else r2(y, pred)
            if not np.isfinite(value):
                raise ValueError(f'Non-finite metric for {key}/{seed}')
            scores.append(value)
        values[key] = float(np.mean(scores))

    source_errors = []
    for row in read_csv(data/'source_summary_values.csv'):
        setting = 'original' if row['setting'] == 'original_refit_dup' else row['setting']
        key = (row['model'], row['target'], row['condition'], setting, row['readout'])
        if key in values:
            source_errors.append(abs(values[key]-float(row['source_value'])))
    if len(source_errors) != provenance['expected']['source_cells']:
        raise ValueError(f'Wrong source-summary coverage: {len(source_errors)}')

    def cell(model, target, condition, setting):
        if condition == 'normal':
            return values[(model, target, 'normal', 'original', 'mlp')]
        return values[(model, target, condition, setting.lower(), 'mlp')]

    comparisons = []
    table = {'exact': 0, 'rounding': 0, 'mismatch': 0}
    figure = {'exact': 0, 'rounding': 0, 'mismatch': 0}
    known = set(tuple(x) for x in provenance['expected']['figure_known_rounding_keys'])
    observed_rounding = set()
    table_key = 'table18' if 'table18' in provenance['expected'] else 'table19'
    for row in read_csv(data/f'paper_values_{table_key}.csv'):
        value = cell(row['model'], row['target'], row['condition'], row['setting'])
        status = 'exact' if quantize(value, '0.001') == row['paper_value'] else 'mismatch'
        table[status] += 1
        comparisons.append(dict(item='Table 18', model=row['model'], target=row['target'], condition=row['condition'], setting=row['setting'], paper_value=row['paper_value'], replay_value=value, status=status))
    for row in read_csv(data/'paper_values_figure5_annotations.csv'):
        value = cell(row['model'], row['target'], 'normal', 'Fixed')-cell(row['model'], row['target'], row['condition'], 'Fixed')
        key = (row['model'], row['target'], row['condition'])
        if quantize(value, '0.01') == row['paper_annotation']:
            status = 'exact'
        elif key in known and abs(value-float(row['paper_annotation'])) <= 0.0101:
            status = 'rounding'
            observed_rounding.add(key)
        else:
            status = 'mismatch'
        figure[status] += 1
        comparisons.append(dict(item='Figure 5', model=row['model'], target=row['target'], condition=row['condition'], setting='Original-Fixed', paper_value=row['paper_annotation'], replay_value=value, status=status))
    passed = (max(source_errors) < 1e-9 and table == provenance['expected'][table_key]
              and figure == provenance['expected']['figure5'] and observed_rounding == known)
    summary = dict(passed=passed, evaluation='stored-prediction metric replay', source_cells=len(source_errors), source_max_abs_error=max(source_errors), table18=table, figure5=figure, test_prediction_rows=sum(len(v[0]) for split in groups.values() for v in split.values()), splits=list(SEEDS), note='Three Figure 5 last-digit differences are preserved from the delivered records.')
    return summary, comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output-dir', type=Path, default=Path('outputs/observation'))
    args = parser.parse_args()
    data, output = args.data_dir.resolve(), args.output_dir.resolve()
    if output == data or data in output.parents or output == Path(__file__).resolve().parent:
        parser.error('Choose an output directory outside the input data and example source directories')
    try:
        summary, rows = calculate(data)
        output.mkdir(parents=True, exist_ok=True)
        with (output/'comparisons.csv').open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader(); writer.writerows(rows)
        (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    except (OSError, ValueError, KeyError, TypeError, EOFError) as exc:
        parser.exit(2, f'Input or output error: {exc}\n')
    print('PASS' if summary['passed'] else 'FAIL')
    print(f"Source metrics: {summary['source_cells']}; max absolute error: {summary['source_max_abs_error']:.3g}")
    print(f'Table 18: {summary["table18"]}')
    print(f'Figure 5: {summary["figure5"]}')
    print(f'Outputs: {output}')
    return 0 if summary['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
