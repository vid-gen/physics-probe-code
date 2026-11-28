"""CPU-only aggregation of observed trial and same-card benchmark costs."""
import argparse
import json
import statistics
from pathlib import Path


def load_records(root, pattern):
    return [json.loads(p.read_text()) for p in Path(root).glob(pattern)]


def summary(values):
    return {'n': len(values), 'median': statistics.median(values), 'min': min(values),
            'max': max(values), 'mean': statistics.mean(values)} if values else None


def costs(records):
    return {kind: summary([r['elapsed_s'] for r in records if ('A' if r['cameras'] == 3 else 'B_' + r['shape']) == kind])
            for kind in ('A', 'B_box', 'B_cylinder')}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--benchmark', required=True)
    ap.add_argument('--benchmark-plan', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--diagnostics-root', help='Include all candidate/smoke/pilot resource peaks and timing-file index')
    a = ap.parse_args()
    bench = Path(a.benchmark)
    runs = json.loads((bench / 'benchmark.json').read_text())
    plan = json.loads(Path(a.benchmark_plan).read_text())
    if [s['workers'] for s in runs['stages']] != [1, 2, 4]:
        raise RuntimeError('Benchmark not complete: require finished 1/2/4-worker stages')
    warmups = {r['trajectory_id'] for r in plan if r.get('benchmark_warmup')}
    trial = load_records(a.data, '_timings/*.json')
    stages, all_records = [], trial.copy()
    for stage in runs['stages']:
        records = load_records(stage['path'], 'worker_*/_timings/*.json')
        if len(records) != len(plan) * stage['workers']:
            raise RuntimeError('Missing per-simulation timing records')
        for r in records:
            proof = r['egl_binding_proof']
            actual = r['renderer_backend']['selected_egl_cuda_identity']['uuid']
            if actual != proof['cuda_uuid']:
                raise RuntimeError('Benchmark CUDA and EGL devices differ')
        all_records.extend(records)
        measured = [r for r in records if r['trajectory_id'] not in warmups]
        if any(p['exit_code'] for p in stage['processes']):
            raise RuntimeError('failed benchmark processes')
        s = dict(stage, per_simulation_seconds=costs(measured), warmup_records=[r for r in records if r['trajectory_id'] in warmups])
        worker_measured_totals = [sum(r['elapsed_s'] for r in measured if r['pid'] == pid) for pid in {r['pid'] for r in measured}]
        s['observed_startup_warmup_and_wrapper_overhead_s'] = max(0., stage['elapsed_seconds'] - max(worker_measured_totals, default=0.))
        init = load_records(stage['path'], 'worker_*/_process/*.json')
        s['process_initialization'] = init
        stages.append(s)
    baseline = stages[0]['per_simulation_seconds']
    for s in stages:
        s['slowdown_vs_one_worker'] = {k: v['median'] / baseline[k]['median'] for k, v in s['per_simulation_seconds'].items() if v and baseline[k]}
        s['throughput_gain_vs_one_worker'] = {k: s['workers'] / ratio for k, ratio in s['slowdown_vs_one_worker'].items()}
    safe = [s['workers'] for s in stages if max(s['slowdown_vs_one_worker'].values()) <= 1.10]
    estimates = []
    for s in stages:
        c = s['per_simulation_seconds']
        if not all(c.values()):
            continue
        for groups in (48, 32):
            total = groups * 6 * sum(c[k]['median'] for k in ('A', 'B_box', 'B_cylinder'))
            wall = total / (4 * s['workers'])
            estimates.append(dict(groups_per_design=groups, simulations=groups*18, videos=groups*30,
                                  gpus=4, workers_per_gpu=s['workers'], total_workers=4*s['workers'],
                                  estimated_warmed_render_seconds=wall, estimated_warmed_render_minutes=wall/60,
                                  estimated_total_minutes_with_observed_startup=(wall+s['observed_startup_warmup_and_wrapper_overhead_s'])/60,
                                  formula='groups*6*(median_A+median_B_box+median_B_cylinder)/(4*workers_per_gpu)',
                                  excludes='queue wait, process import/init, first-scene compilation; see measured process initialization and warmup records'))
    result = dict(method='existing <node> queue; 1/2/4 processes share one queue-assigned GPU; stage warmup excluded from per-simulation comparison',
                  caveat='Shared-node load and small benchmark sample affect timings; four-GPU estimates assume comparable load and independent GPU throughput.',
                  no_material_slowdown_threshold=1.10, max_tested_workers_within_10percent=max(safe) if safe else None,
                  trial_per_simulation_seconds=costs(trial), trial_simulations=len(trial),
                  process_gpu_peak_mb=max((r['gpu_peak_mb'] for r in all_records if r.get('gpu_peak_mb') is not None), default=None),
                  process_sampled_rss_peak_mb=max((r['rss_peak_mb'] for r in all_records if r.get('rss_peak_mb') is not None), default=None),
                  process_lifetime_rss_peak_mb=max((r['process_rss_lifetime_peak_mb'] for r in all_records if r.get('process_rss_lifetime_peak_mb') is not None), default=None),
                  stages=stages, full_render_estimates=estimates, trial_per_simulation=trial)
    if a.diagnostics_root:
        diagnostic_records = [(p, json.loads(p.read_text())) for p in Path(a.diagnostics_root).glob('**/_timings/*.json')]
        peaks = {}
        for key in ('gpu_peak_mb', 'rss_peak_mb', 'process_rss_lifetime_peak_mb'):
            valid = [(p, r) for p, r in diagnostic_records if r.get(key) is not None]
            if valid:
                path, record = max(valid, key=lambda v: v[1][key])
                peaks[key] = {'value': record[key], 'timing_file': str(path.resolve())}
        result['all_diagnostic_resource_peaks'] = peaks
        result['all_diagnostic_timing_index'] = [dict(timing_file=str(p.resolve()), **{k: r.get(k) for k in ('trajectory_id','frames','cameras','elapsed_s','gpu_peak_mb','rss_peak_mb','process_rss_lifetime_peak_mb')}) for p, r in diagnostic_records]
    Path(a.out).write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ('trial_simulations','process_gpu_peak_mb','process_sampled_rss_peak_mb','max_tested_workers_within_10percent','full_render_estimates')}, indent=2))


if __name__ == '__main__':
    main()
