#!/usr/bin/env python3
"""Apply released V-JEPA 2.1 readout heads to eight stored feature samples.

This CPU example exercises preprocessing, PCA projection, and ridge prediction
using the experiment's original head_predict implementation. The input features
were saved after the frozen native predictor; this example does not execute the
video encoder or the native predictor.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path
import sys
import zipfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / 'data' / 'native_readout'
CASES = (
    ('friction', 'future_displacement'),
    ('rotation', 'future_angle'),
)
HEAD_KEYS = ('pp_mean', 'pp_scale', 'components', 'mean', 'intercept', 'weight')
TOLERANCE = 1e-10


def load_native_core():
    """Load the released implementation without importing GPU training packages."""
    sys.dont_write_bytecode = True
    path = ROOT / 'code' / 'interventions_editors' / 'native' / 'core.py'
    spec = importlib.util.spec_from_file_location('physics_probe_native_demo_core', path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot load released readout implementation: {path}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_case(data, scene):
    def array(name):
        return np.asarray(data[f'{scene}__{name}'])

    head = {key: array(key) for key in HEAD_KEYS}
    features = array('features')
    truth = array('truth')
    reference = array('reference_prediction')
    episodes = array('episode_id')
    if features.ndim != 2 or len(features) == 0:
        raise ValueError(f'{scene}: features must be a nonempty two-dimensional array')
    n, d = features.shape
    if truth.shape != (n,) or reference.shape != (n,) or episodes.shape != (n,):
        raise ValueError(f'{scene}: feature, truth, reference, and episode counts must agree')
    if head['pp_mean'].shape != (d,) or head['pp_scale'].shape != (d,):
        raise ValueError(f'{scene}: preprocessing dimensions do not match the features')
    components = head['components']
    if components.ndim != 2 or components.shape[1] != d:
        raise ValueError(f'{scene}: invalid PCA component dimensions')
    k = components.shape[0]
    if head['mean'].shape != (k,) or head['weight'].shape != (k,) or head['intercept'].shape != ():
        raise ValueError(f'{scene}: invalid ridge-head dimensions')
    for name, value in list(head.items()) + [('features', features), ('truth', truth), ('reference', reference)]:
        if not np.all(np.isfinite(value)):
            raise ValueError(f'{scene}: {name} contains a non-finite value')
    if np.any(head['pp_scale'] <= 0):
        raise ValueError(f'{scene}: preprocessing scales must be positive')
    head['intercept'] = float(head['intercept'])
    return head, features, truth, reference, episodes


def run(input_file, output_dir):
    input_file = input_file.resolve()
    output_dir = output_dir.resolve()
    if output_dir == input_file.parent or input_file.parent in output_dir.parents:
        raise ValueError('Choose an output directory outside the input-data directory')
    core = load_native_core()
    checks = []
    predictions = []
    with np.load(input_file, allow_pickle=False) as data:
        for scene, target in CASES:
            head, features, truth, reference, episodes = read_case(data, scene)
            prediction = core.head_predict(head, features)
            if prediction.shape != reference.shape or not np.all(np.isfinite(prediction)):
                raise ValueError(f'{scene}: readout returned invalid predictions')
            error = np.abs(prediction - reference)
            maximum = float(error.max())
            checks.append({
                'scene': scene,
                'target': target,
                'samples': len(truth),
                'feature_dimensions': features.shape[1],
                'maximum_absolute_error': maximum,
                'subset_r2': core.r2(truth, prediction),
                'reference_subset_r2': core.r2(truth, reference),
                'passed': maximum <= TOLERANCE,
            })
            for episode, y, stored, predicted, difference in zip(episodes, truth, reference, prediction, error):
                predictions.append({
                    'scene': scene, 'target': target, 'episode_id': str(episode),
                    'truth': float(y), 'stored_prediction': float(stored),
                    'prediction': float(predicted), 'absolute_error': float(difference),
                })
    passed = all(check['passed'] for check in checks)
    summary = {
        'status': 'passed' if passed else 'failed',
        'mode': 'released readout heads applied to stored predicted-token features',
        'numpy_version': np.__version__,
        'absolute_tolerance': TOLERANCE,
        'total_predictions': len(predictions),
        'maximum_absolute_error': max(check['maximum_absolute_error'] for check in checks),
        'cases': checks,
        'interpretation': 'Subset metrics describe these demonstration samples; paper metrics use the complete evaluation sets.',
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    with (output_dir / 'predictions.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(predictions)
    for check in checks:
        print(f"{check['scene']}: {check['samples']} predictions, max absolute error {check['maximum_absolute_error']:.3g}")
    print(f"{summary['status'].upper()}: {len(predictions)} predictions; outputs: {output_dir}")
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-file', type=Path, default=DATA / 'samples.npz',
                        help='NPZ bundle in the documented demonstration format')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs' / 'native_readout')
    args = parser.parse_args()
    try:
        return run(args.input_file, args.output_dir)
    except (OSError, ValueError, KeyError, RuntimeError, EOFError, zipfile.BadZipFile) as error:
        print(f'ERROR: {error}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
