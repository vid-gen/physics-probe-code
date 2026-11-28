"""VDA-B native depth evaluation (one run per variant x sequence, reads raw/*.npy).

Scored frames: frames with an associated depth map and >0 valid pixels. Subsets:
  all      = all scored frames (settings covering the whole sequence)
  first500 = first 500 frames of the bonn_full offline output (approximate literature comparison)
  from32   = scored frames from frame 32 onwards (warm-up control; stream = warm-up 32, stream_from24 = warm-up 8,
             stream_from32 = cold start; offline/current as references)
For every setting x subset x alignment domain (disp main / depth secondary) x coefficients (oracle_window main /
prefix_1,8,32 / oracle_frame reference): per-frame AbsRel, delta1 -> sequence mean (frame average); prefix rows also report
the mean over frames outside the prefix; TAE (masked / unmasked GT-inconsistent pixels) and static jitter (TAE_COEFS only).
Products (OUT/<variant>/<seq>/): assoc.csv, mask.npz (packbits), coverage.csv/json, frame_metrics.csv, coefs.json,
  seq_summary.csv, audit.json, eval_done.json."""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_data as D
import vn_metrics as M

PREFIXES = (1, 8, 32)
TAE_COEFS = ('oracle_window', 'prefix_8', 'oracle_frame')
FROM32_SETTINGS = ('offline', 'stream', 'current', 'stream_from24', 'stream_from32')
WARM = 32
VERSION = 'vn_eval v1.0'


def write_csv(path, header, rows):
    tmp = str(path) + '.tmp'
    with open(tmp, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    os.replace(tmp, path)


def fmt(x):
    return '' if x is None else (f'{x:.6g}' if isinstance(x, float) else x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', required=True, choices=D.VARIANTS)
    ap.add_argument('--seq', required=True)
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    import torch
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    sd = D.seq_out(a.variant, a.seq); rd = sd / 'raw'
    settings = [s for s in ['offline', 'stream', 'current', 'reverse', 'shuffle_s0', 'shuffle_s1', 'shuffle_s2',
                            'stream_from24', 'stream_from32'] if (rd / f'{s}.json').exists()]
    done = sd / 'eval_done.json'
    if done.exists() and not a.force and json.loads(done.read_text()).get('settings') == settings:
        print('[vn_eval] skip (done)', flush=True); return
    assert settings, f'no raw outputs in {rd}'
    t0 = time.time()
    spec = D.build_spec(a.variant, a.seq)
    D.write_assoc_csv(spec, sd / 'assoc.csv')
    H, W = 480, 640
    gt_np, valid_np = D.load_gt(spec['depth_paths'], (H, W))
    N = spec['n']
    np.savez_compressed(sd / 'mask.npz', valid_packbits=np.packbits(valid_np, axis=-1), shape=np.array(valid_np.shape),
                        note='GT valid pixels (0.001,10] m; np.unpackbits(valid_packbits, axis=-1)[..., :W].astype(bool)')
    nvalid = valid_np.sum((1, 2))
    scored_all = [i for i in range(N) if nvalid[i] > 0]
    cov = dict(n_frames=N, n_assoc=int(spec['has_assoc'].sum()), n_no_assoc=int((~spec['has_assoc']).sum()),
               n_assoc_zero_valid=int(((nvalid == 0) & spec['has_assoc']).sum()), n_scored=len(scored_all),
               valid_ratio_mean_all=float((nvalid / (H * W)).mean()),
               valid_ratio_mean_scored=float((nvalid[scored_all] / (H * W)).mean()),
               valid_ratio_min_scored=float((nvalid[scored_all] / (H * W)).min()),
               valid_ratio_p10_scored=float(np.percentile(nvalid[scored_all] / (H * W), 10)),
               n_pose_ok=int(spec['pose_ok'].sum()), n_scored_pose_ok=int(spec['pose_ok'][scored_all].sum()))
    (sd / 'coverage.json').write_text(json.dumps(cov, indent=1))
    write_csv(sd / 'coverage.csv', ['eval_idx', 'has_gt_assoc', 'n_valid', 'valid_ratio', 'pose_ok'],
              [[i, int(spec['has_assoc'][i]), int(nvalid[i]), f'{nvalid[i] / (H * W):.6f}', int(spec['pose_ok'][i])]
               for i in range(N)])
    gt = torch.from_numpy(gt_np).to(dev); valid = torch.from_numpy(valid_np).to(dev)
    del gt_np
    fm_rows, sum_rows, coefs, audit, tae_cache = [], [], {}, {}, {}
    metas = {}
    for s in settings:
        meta = json.loads((rd / f'{s}.json').read_text()); metas[s] = meta
        cov_idx = np.array(meta['covered_eval_idx'])
        arr = np.load(rd / f'{s}.npy')
        raw = torch.zeros((N, H, W), dtype=torch.float16, device=dev)
        raw[torch.as_tensor(cov_idx, device=dev)] = torch.from_numpy(arr).to(dev)
        del arr
        covered = set(cov_idx.tolist())
        subsets = {}
        if len(cov_idx) == N:
            subsets['all'] = scored_all
        if s in FROM32_SETTINGS:
            subsets['from32'] = [i for i in scored_all if i >= WARM and i in covered]
        if a.variant == 'bonn_full' and s == 'offline':
            subsets['first500'] = [i for i in scored_all if i < 500]
        coefs[s] = {}
        for dom in M.DOMAINS:
            st = M.frame_stats(raw, gt, valid, dom)
            for sub, sc in subsets.items():
                cf, rec = M.coefficients(st, sc, PREFIXES)
                coefs[s].setdefault(sub, {})[dom] = rec
                for cname, sb in cf.items():
                    idx = torch.as_tensor(sc, device=dev)
                    ar, d1 = M.frame_metrics(raw[idx], gt[idx], valid[idx], sb[sc], dom)
                    for k, i in enumerate(sc):
                        fm_rows.append([s, sub, dom, cname, i, f'{ar[k]:.6g}', f'{d1[k]:.6g}', int(nvalid[i])])
                    tae = tae_u = px = jit = None; npair = None
                    if cname in TAE_COEFS:
                        fn = (lambda ids, sb=sb, dom=dom: M.aligned_depth(raw[ids], sb[ids], dom))
                        key = tuple(sc)
                        if key not in tae_cache:
                            tae_cache[key] = M.TaePairs(gt, valid, spec['K'], spec['T_wc'], spec['pose_ok'], sc, 0.05)
                        tr = tae_cache[key](fn)
                        tae, tae_u, npair, px = tr['tae'], tr['tae_unmasked'], tr['n_pairs'], tr['kept_px']
                        jit = M.static_jitter_chunked(fn, gt, valid, sc)
                    row = dict(setting=s, subset=sub, domain=dom, coef=cname, n_scored=len(sc),
                               abs_rel=M.nanmean(ar), delta1=M.nanmean(d1), abs_rel_post=None, delta1_post=None,
                               tae=tae, tae_unmasked=tae_u, tae_pairs=npair, tae_kept_px=px, static_jitter=jit,
                               scale=float(sb[sc[0], 0]) if cname != 'oracle_frame' else None,
                               shift=float(sb[sc[0], 1]) if cname != 'oracle_frame' else None)
                    if cname.startswith('prefix_'):
                        k = int(cname.split('_')[1])
                        row['abs_rel_post'] = M.nanmean(ar[k:]); row['delta1_post'] = M.nanmean(d1[k:])
                    sum_rows.append(row)
        aud = dict(finite=meta['finite'], n_negative=meta['n_negative'], fp16_max_rel_err=meta['fp16_max_rel_err'],
                   sec_per_frame=meta['sec_per_frame'], peak_vram_gb=meta['peak_vram_gb'], repeat=meta.get('repeat'),
                   raw_min=meta['min'], raw_max=meta['max'], raw_mean=meta['mean'])
        if meta.get('perm') is not None:
            p = np.array(meta['perm'])
            aud['perm_is_bijection'] = bool(np.array_equal(np.sort(p), np.arange(N)))
            aud['perm_identity_frac'] = float((p == np.arange(N)).mean())
        audit[s] = aud
        del raw
        torch.cuda.empty_cache()
        print(f'[vn_eval] {s} done {time.time() - t0:.0f}s', flush=True)
    if 'stream' in settings and 'current' in settings:
        a0 = np.load(rd / 'stream.npy', mmap_mode='r')[0]; b0 = np.load(rd / 'current.npy', mmap_mode='r')[0]
        audit['stream_vs_current_frame0_bitwise'] = bool(np.array_equal(a0, b0))
    for s in ('stream_from24', 'stream_from32'):
        if s in settings and 'current' in settings:
            st_ = int(s[len('stream_from'):])
            a0 = np.load(rd / f'{s}.npy', mmap_mode='r')[0]; b0 = np.load(rd / 'current.npy', mmap_mode='r')[st_]
            audit[f'{s}_frame0_vs_current_bitwise'] = bool(np.array_equal(a0, b0))
    dt = np.abs(spec['dep_dt_ms'][spec['has_assoc']])
    audit['association'] = dict(rule='nearest timestamp |dt|<=20ms; ' + ('Bonn nearest (manifest depth_path_assoc)' if a.variant.startswith('bonn') else 'TUM one-to-one'),
                                dt_median_ms=float(np.median(dt)), dt_max_ms=float(dt.max()), n_dt_gt_16p7ms=int((dt > 16.7).sum()),
                                n_no_assoc=int((~spec['has_assoc']).sum()), rgb_ts_sorted=spec['rgb_ts_sorted'],
                                n_rgb_total=spec['n_rgb_total'], n_depth_total=spec['n_depth_total'])
    pdt = np.abs(spec['pose_dt_ms'])
    audit['pose'] = dict(n_pose_ok=int(spec['pose_ok'].sum()), pose_dt_median_ms=float(np.nanmedian(pdt)), pose_dt_max_ms=float(np.nanmax(pdt)),
                         gt_self_reproj=M.gt_reproj_check(gt, valid, spec['K'], spec['T_wc'], spec['pose_ok'], scored_all))
    if a.variant.startswith('bonn') and 'offline' in settings:
        ip = spec['depth_paths_index_pairing']
        n_diff = sum(x != y for x, y in zip(ip, spec['depth_paths']))
        r = dict(n_frames_depth_differs=int(n_diff))
        if n_diff:
            g2, v2 = D.load_gt(ip, (H, W))
            g2 = torch.from_numpy(g2).to(dev); v2 = torch.from_numpy(v2).to(dev)
            sc2 = [i for i in range(N) if bool(v2[i].any())]
            raw = torch.from_numpy(np.load(rd / 'offline.npy')).to(dev)
            st = M.frame_stats(raw, g2, v2, 'disp'); cf, _ = M.coefficients(st, sc2, ())
            idx = torch.as_tensor(sc2, device=dev)
            ar, d1 = M.frame_metrics(raw[idx], g2[idx], v2[idx], cf['oracle_window'][sc2], 'disp')
            r.update(abs_rel_index_pairing=M.nanmean(ar), delta1_index_pairing=M.nanmean(d1), n_scored=len(sc2))
            del raw, g2, v2
        audit['offline_index_pairing_disp_window'] = r
    write_csv(sd / 'frame_metrics.csv', ['setting', 'subset', 'domain', 'coef', 'eval_idx', 'abs_rel', 'delta1', 'n_valid'], fm_rows)
    keys = ['setting', 'subset', 'domain', 'coef', 'n_scored', 'abs_rel', 'delta1', 'abs_rel_post', 'delta1_post', 'tae',
            'tae_unmasked', 'tae_pairs', 'tae_kept_px', 'static_jitter', 'scale', 'shift']
    write_csv(sd / 'seq_summary.csv', ['variant', 'seq'] + keys, [[a.variant, a.seq] + [fmt(r[k]) for k in keys] for r in sum_rows])
    (sd / 'coefs.json').write_text(json.dumps(coefs, indent=1))
    (sd / 'audit.json').write_text(json.dumps(audit, indent=1))
    done.write_text(json.dumps(dict(version=VERSION, settings=settings, seconds=time.time() - t0,
                                    time=time.strftime('%F %T')), indent=1))
    print(f'[vn_eval] {a.variant}/{a.seq} done in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
