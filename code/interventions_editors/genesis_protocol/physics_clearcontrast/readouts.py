"""Frozen-representation readouts on all layers for the clean-trajectory Genesis set.

Training a readout is not training the encoder: only small Ridge / Logistic weights are fitted here.
Camera and colour are fixed in this set; no cross-camera or cross-colour generalisation is run.  The three split seeds
are repeated evaluations on the same independent trajectories, not three new datasets, and are never pooled to inflate
the sample size.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from common import DATA, ROOT, SEEDS, TASKS, dump, sha

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss, roc_auc_score

from feature_integrity import verified_video
from probe_math import (ALPHAS, Representation, angular_errors, decomposition,
                        fit_decomposed, r2, regress_fit, regress_predict)

TARGETS = {
    'mass': ['mass_log10', 'future_displacement'],
    'force': ['force', 'future_displacement'],
    'friction': ['friction', 'speed_mean', 'future_displacement'],
    'gravity': ['gravity', 'position_z', 'acceleration_z', 'future_drop', 'future_velocity_z'],
    'rotation': ['damping', 'omega_mean', 'omega_signed_mean', 'omega_terminal', 'future_omega', 'future_angle'],
    'contact': ['future_contact', 'future_displacement'],
    'direction': ['direction', 'speed_mean', 'future_displacement'],
    'kinematics': ['position_x', 'position_y', 'position_z', 'vx', 'vy', 'vz',
                   'speed_mean', 'speed_vector_mean', 'speed_horizontal', 'speed_vertical_abs', 'future_displacement',
                   'future_velocity_x', 'future_velocity_y', 'future_velocity_z'],
    'acceleration': ['acceleration_x', 'acceleration_y', 'acceleration_z',
                     'acceleration_mag', 'future_displacement'],
}
MAIN = {task: targets[0] for task, targets in TARGETS.items()}
SPACES = ['pca16', 'raw']
MODES = ['ordered', 'static', 'terminal', 'global']


def feature_key(task, mode):
    pool = 'delta' if task == 'direction' else 'target'
    return 'ordered_global' if mode == 'global' else f'{mode}_{pool}'


def split_value(row, seed):
    if 'splits' in row:
        return row['splits'].get(str(seed), row['splits'].get(seed))
    return row.get(f'split_{seed}')


def split_masks(rows, seed):
    names = np.array([split_value(row, seed) for row in rows])
    if not set(names) <= {'train', 'val', 'test'}:
        raise ValueError(f'unknown split labels: {set(names)}')
    train, val, test = (names == name for name in ('train', 'val', 'test'))
    groups = np.array([str(row['group']) for row in rows])
    trajectories = np.array([row['trajectory_id'] for row in rows])
    for left, right in ((train, val), (train, test), (val, test)):
        assert not set(groups[left]) & set(groups[right]), 'a base-condition group must not span splits'
        assert not set(trajectories[left]) & set(trajectories[right]), 'a trajectory must not span splits'
    if min(train.sum(), val.sum(), test.sum()) < 2:
        raise ValueError('train, validation and test each need at least two independent videos')
    if len(set(trajectories)) != len(trajectories):
        raise ValueError('with the fixed camera, each trajectory keeps exactly one video; no double counting')
    return train, val, test


def assemble(task, modes):
    labels = json.loads((ROOT / 'labels.json').read_text(encoding='utf-8'))
    by_episode = {row['episode_id']: row for row in labels if 'episode_id' in row}
    by_trajectory = {row['trajectory_id']: row for row in labels}
    rows = []
    for plan_row in json.loads((ROOT / 'view_plan.json').read_text(encoding='utf-8')):
        if plan_row['task'] != task:
            continue
        label = by_episode.get(plan_row['episode_id'], by_trajectory.get(plan_row['trajectory_id']))
        if label is None:
            raise KeyError(f'no ground-truth labels for {plan_row["episode_id"]}')
        row = {**plan_row, **label}
        if 'labels' in row:
            row.update(row['labels'])
        rows.append(row)
    if not rows:
        raise ValueError(f'{task} has no data')
    camera_colors = {(row['camera_id'], row['color']) for row in rows}
    assert len(camera_colors) == 1, f'camera and colour must be fixed in this set: {camera_colors}'
    keys = [feature_key(task, mode) for mode in modes]
    features = {key: [] for key in keys}
    for row in rows:
        _, current_video_sha = verified_video(DATA / 'episodes' / row['episode_id'])
        with np.load(DATA / 'features' / (row['episode_id'] + '.npz')) as archive:
            assert str(archive['episode_id']) == row['episode_id']
            assert int(archive['prefix_frames']) == int(row['prefix_frames'])
            assert str(archive['protocol_sha']) == sha(ROOT / 'results/feature_protocol.json')
            for key in keys:
                value = archive[key]
                assert value.shape == (24, 1024) and np.isfinite(value).all()
                features[key].append(value)
    return rows, {key: np.stack(values).astype(np.float64) for key, values in features.items()}


def y_for(rows, target):
    if target == 'direction':
        y = np.array([[row['direction_cos'], row['direction_sin']] for row in rows], dtype=float)
        assert np.allclose(np.linalg.norm(y, axis=1), 1, atol=1e-7)
    else:
        y = np.array([row[target] for row in rows], dtype=float)
    if not np.isfinite(y).all():
        raise ValueError(f'{target} labels contain non-finite values')
    return y


def metric(y, prediction, target, groups=None):
    if target == 'future_contact':
        return dict(auroc=float(roc_auc_score(y, prediction)) if len(np.unique(y)) == 2 else None,
                    balanced_accuracy=float(balanced_accuracy_score(y, prediction >= .5)),
                    log_loss=float(log_loss(y, prediction, labels=[0, 1])))
    if target == 'direction':
        errors = angular_errors(y, prediction)
        return dict(angle_mae_deg=float(errors.mean()), within_15deg=float((errors <= 15).mean()),
                    vector_r2=r2(y, prediction),
                    near_zero_prediction_fraction=float((np.linalg.norm(prediction, axis=1) < 1e-8).mean()))
    rho = spearmanr(y, prediction).statistic if np.std(y) > 1e-12 and np.std(prediction) > 1e-12 else None
    result = dict(r2=r2(y, prediction), mae=float(np.mean(np.abs(y - prediction))),
                  rmse=float(np.sqrt(np.mean((y - prediction) ** 2))),
                  spearman=float(rho) if rho is not None and np.isfinite(rho) else None)
    if groups is not None:
        centered_y, centered_p = y.copy(), prediction.copy()
        group_directions = []
        for group in np.unique(groups):
            indices = np.flatnonzero(groups == group)
            centered_y[indices] -= centered_y[indices].mean()
            centered_p[indices] -= centered_p[indices].mean()
            directions = []
            for i, left in enumerate(indices):
                for right in indices[i + 1:]:
                    difference = y[right] - y[left]
                    if abs(difference) < 1e-10:
                        continue
                    predicted_difference = prediction[right] - prediction[left]
                    directions.append(.5 if abs(predicted_difference) < 1e-10 else float(difference * predicted_difference > 0))
            if directions:
                group_directions.append(float(np.mean(directions)))
        result['within_group_r2'] = r2(centered_y, centered_p)
        result['pair_direction'] = float(np.mean(group_directions)) if group_directions else None
        result['pair_direction_groups'] = len(group_directions)
    return result


def bootstrap(y, prediction, groups, target, seed, repetitions=1000):
    rng = np.random.default_rng(seed)
    group_rows = [np.flatnonzero(groups == group) for group in np.unique(groups)]
    key = 'auroc' if target == 'future_contact' else 'angle_mae_deg' if target == 'direction' else 'r2'
    scores = []
    for _ in range(repetitions):
        indices = np.concatenate([group_rows[i] for i in rng.integers(len(group_rows), size=len(group_rows))])
        if key == 'auroc':
            value = roc_auc_score(y[indices], prediction[indices]) if len(np.unique(y[indices])) == 2 else None
        elif key == 'angle_mae_deg':
            value = angular_errors(y[indices], prediction[indices]).mean()
        else:
            value = r2(y[indices], prediction[indices])
        if value is not None and np.isfinite(value):
            scores.append(float(value))
    return dict(metric=key, interval95=np.quantile(scores, [.025, .975]).tolist() if scores else None,
                resampling_unit='independent_base_condition_group', requested=repetitions,
                valid=len(scores), groups=len(group_rows))


def constant_prediction(y_dev, count, target):
    if target == 'direction':
        angles = np.arctan2(y_dev[:, 1], y_dev[:, 0])
        choices = np.unique(angles)
        losses = [np.abs(np.angle(np.exp(1j * (angles - value)))).mean() for value in choices]
        theta = choices[int(np.argmin(losses))]
        return np.tile([np.cos(theta), np.sin(theta)], (count, 1))
    return np.full(count, y_dev.mean())


def fit_classifier(x, y, alpha):
    if set(np.unique(y)) != {0., 1.}:
        raise ValueError('the contact training set must contain both positive and negative examples')
    model = LogisticRegression(C=1 / alpha, class_weight='balanced',
                               solver='lbfgs', max_iter=2000, tol=1e-8).fit(x, y)
    assert model.n_iter_.max() < 2000, 'Logistic did not converge; refusing to accept silently'
    return model


def run_feature(rows, x, task, seed, space, mode, *, repetitions=1000, output_root=None):
    """Full selection / locking procedure for one task, one split, one representation space and one observation condition."""
    base = ROOT / 'results/readouts' if output_root is None else Path(output_root)
    output = base / f'{task}_{seed}_{space}_{mode}'
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'summary.json').exists():
        return json.loads((output / 'summary.json').read_text())
    train, val, test = split_masks(rows, seed)
    dev = train | val
    groups = np.array([str(row['group']) for row in rows])
    labels = {target: y_for(rows, target) for target in TARGETS[task]}
    if task == 'direction':
        directions = np.round(np.arctan2(labels['direction'][:, 1], labels['direction'][:, 0]), 8)
        assert len(np.unique(directions)) >= 16, 'the direction task needs at least 16 distinct directions'
        assert not set(directions[dev]) & set(directions[test]), 'test directions must not occur in the development set'
    grids = {target: [] for target in labels}
    curves = {target: [] for target in labels}
    best = {}
    skipped = {}
    for target, y in labels.items():
        if np.sum((y[train] - y[train].mean(0)) ** 2) < 1e-18:
            skipped[target] = 'training labels have no variance; this quantity cannot be tested and no spurious R^2 is reported'
    for layer in range(x.shape[1]):
        preprocessing = Representation().fit(x[train, layer], space)
        z = preprocessing.transform(x[:, layer])
        train_factor = decomposition(z[train])
        refit_preprocessing = Representation().fit(x[dev, layer], space)
        z_dev = refit_preprocessing.transform(x[:, layer])
        dev_factor = decomposition(z_dev[dev])
        for target, y in labels.items():
            if target in skipped:
                continue
            settings = []
            for alpha in ALPHAS:
                if target == 'future_contact':
                    model = fit_classifier(z[train], y[train], alpha)
                    prediction = model.predict_proba(z[val])[:, 1]
                    loss = float(log_loss(y[val], prediction, labels=[0, 1]))
                else:
                    model = fit_decomposed(train_factor, y[train], alpha)
                    prediction = regress_predict(model, z[val])
                    loss = float(np.mean((prediction - y[val]) ** 2))
                settings.append(dict(layer=layer + 1, alpha=alpha, val_loss=loss))
            setting = min(settings, key=lambda item: (item['val_loss'], item['alpha']))
            grids[target].extend(settings)
            if target == 'future_contact':
                model = fit_classifier(z_dev[dev], y[dev], setting['alpha'])
                prediction = model.predict_proba(z_dev)[:, 1]
                parameters = dict(mean=np.zeros(z_dev.shape[1]), intercept=model.intercept_, weight=model.coef_.T)
            else:
                model = fit_decomposed(dev_factor, y[dev], setting['alpha'])
                prediction = regress_predict(model, z_dev)
                parameters = dict(mean=model[0], intercept=model[1], weight=model[2])
            curves[target].append(dict(setting=setting, test=metric(y[test], prediction[test], target, groups[test])))
            candidate_key = (setting['val_loss'], setting['layer'], setting['alpha'])
            previous_key = tuple(best[target]['setting'][name] for name in ('val_loss', 'layer', 'alpha')) if target in best else None
            if previous_key is None or candidate_key < previous_key:
                best[target] = dict(setting=setting, prediction=prediction.copy(),
                                    parameters=parameters, preprocessing=refit_preprocessing)
    summaries = []
    for target, y in labels.items():
        target_path = output / target
        target_path.mkdir(exist_ok=True)
        if target in skipped:
            result = dict(task=task, target=target, seed=seed, space=space, mode=mode,
                          status='not_testable', reason=skipped[target])
            dump(target_path / 'summary.json', result)
            summaries.append(result)
            continue
        selected = best[target]
        prediction = selected['prediction']
        pp = selected['preprocessing']
        constant = constant_prediction(y[dev], len(rows), target)
        np.savez_compressed(target_path / 'locked_head.npz', pp_mean=pp.mean, pp_scale=pp.scale,
            components=np.empty((0, 0)) if pp.components is None else pp.components,
            head_kind='logistic' if target == 'future_contact' else 'ridge',
            **selected['parameters'])
        np.savez_compressed(target_path / 'predictions.npz', truth=y, prediction=prediction,
            constant=constant, episode_id=np.array([row['episode_id'] for row in rows]),
            trajectory_id=np.array([row['trajectory_id'] for row in rows]), group=groups,
            split=np.array([split_value(row, seed) for row in rows]))
        summary = dict(task=task, target=target, seed=seed, space=space, mode=mode,
            status='complete', setting=selected['setting'], frozen_encoder=True,
            head_kind='logistic' if target == 'future_contact' else 'ridge',
            train_samples=int(train.sum()), val_samples=int(val.sum()), test_samples=int(test.sum()),
            train_groups=len(np.unique(groups[train])), val_groups=len(np.unique(groups[val])),
            test_groups=len(np.unique(groups[test])),
            metrics=metric(y[test], prediction[test], target, groups[test]),
            constant=metric(y[test], constant[test], target, groups[test]),
            bootstrap=bootstrap(y[test], prediction[test], groups[test], target, seed, repetitions),
            all_layers=curves[target], head_sha=sha(target_path / 'locked_head.npz'),
            selection='only validation loss; refit train+val; test not used for selection')
        dump(target_path / 'validation_grid.json', grids[target])
        dump(target_path / 'summary.json', summary)
        summaries.append(summary)
    dump(output / 'summary.json', summaries)
    return summaries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--tasks', nargs='+', choices=TASKS, default=TASKS)
    parser.add_argument('--modes', nargs='+', choices=MODES, default=MODES)
    parser.add_argument('--spaces', nargs='+', choices=SPACES, default=SPACES)
    parser.add_argument('--seeds', nargs='+', type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument('--bootstrap', type=int, default=1000)
    parser.add_argument('--deadline-unix', type=float, default=0)
    args = parser.parse_args()
    complete = json.loads((ROOT / 'results/feature_complete.json').read_text())
    assert complete['status'] == 'passed'
    assert complete['protocol_sha'] == sha(ROOT / 'results/feature_protocol.json')
    assert set(complete['future_isolation_tasks']) >= set(TASKS)
    isolation = json.loads((ROOT / 'results/future_isolation.json').read_text())
    assert isolation['status'] == 'passed'
    assert {row['task'] for row in isolation['checks'] if row['all_24_layers_equal']} >= set(TASKS)
    protocol = dict(script_sha=sha(__file__), math_sha=sha(Path(__file__).with_name('probe_math.py')),
        integrity_code_sha=sha(Path(__file__).with_name('feature_integrity.py')),
        plan_sha=sha(ROOT / 'plan.json'), labels_sha=sha(ROOT / 'labels.json'),
        feature_protocol_sha=sha(ROOT / 'results/feature_protocol.json'),
        targets=TARGETS, seeds=SEEDS, spaces=SPACES, feature_modes=MODES, alphas=ALPHAS,
        bootstrap_repetitions=args.bootstrap, fixed_camera_and_color=True,
        selection='per-layer alpha by val; main layer by val; refit train+val; evaluate test',
        temporal_feature='direction: late-minus-early target; other tasks: target mean',
        group_split=True, test_direction_held_out=True, pretrained_encoder_frozen=True)
    protocol_path = ROOT / 'results/readout_protocol.json'
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text()) == protocol, 'readout protocol changed; old results may not be concatenated'
    else:
        dump(protocol_path, protocol)
    started = time.time()
    stopped = False
    for task in args.tasks:
        rows, features = assemble(task, args.modes)
        for seed in args.seeds:
            for space in args.spaces:
                for mode in args.modes:
                    if args.deadline_unix and time.time() >= args.deadline_unix:
                        stopped = True
                        break
                    key = feature_key(task, mode)
                    results = run_feature(rows, features[key], task, seed, space, key,
                                          repetitions=args.bootstrap)
                    state = dict(status='running', task=task, seed=seed, space=space, mode=key,
                                 targets=len(results), seconds=time.time() - started)
                    dump(ROOT / 'results/readout_state.json', state)
                    print(json.dumps(state), flush=True)
                if stopped:
                    break
            if stopped:
                break
        if stopped:
            break
    all_results = []
    for path in sorted((ROOT / 'results/readouts').glob('*/summary.json')):
        all_results.extend(json.loads(path.read_text()))
    dump(ROOT / 'results/all_readouts.json', all_results)
    expected = sum(len(targets) for targets in TARGETS.values()) * len(SEEDS) * len(SPACES) * len(MODES)
    state = dict(status='paused_deadline' if stopped else 'complete_requested',
                 results=len(all_results), full_protocol_expected=expected,
                 full_protocol_complete=len(all_results) == expected, seconds=time.time() - started)
    dump(ROOT / 'results/readout_state.json', state)
    print(json.dumps(state), flush=True)


if __name__ == '__main__':
    main()
