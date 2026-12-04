"""Aggregation of the VDA-B native-depth evaluation: reads OUT/<variant>/<seq>/seq_summary.csv and writes the
concatenated summary.csv (all rows) plus the dataset means used in Table 22 and in the appendix text.

load(), get() and dmean() are the functions of the original aggregation script, unchanged; the original script
additionally rendered an internal Markdown report, which is omitted here. The dataset-mean CSV writer at the end is
added for the release (dataset mean = mean of the per-sequence means, as in the VDA evaluation).
Usage: python vn_aggregate_core.py --csv summary.csv --means dataset_means.csv [--variants bonn_lit bonn_full tum_full]
"""
import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn_data as D


def load(variants):
    rows, cov, aud, seqs = [], {}, {}, {}
    for v in variants:
        for s in D.seqs_of(v):
            sd = D.seq_out(v, s)
            if not (sd / 'eval_done.json').exists():
                continue
            seqs.setdefault(v, []).append(s)
            with open(sd / 'seq_summary.csv') as fh:
                rows += list(csv.DictReader(fh))
            cov[(v, s)] = json.loads((sd / 'coverage.json').read_text())
            aud[(v, s)] = json.loads((sd / 'audit.json').read_text())
    return rows, cov, aud, seqs


def get(rows, **kw):
    out = [r for r in rows if all(r[k] == v for k, v in kw.items())]
    return out


def dmean(rows, v, seqs, key, **kw):
    """Dataset mean = mean of the per-sequence means (VDA evaluation protocol); nan if a sequence is missing."""
    vals = []
    for s in seqs:
        r = get(rows, variant=v, seq=s, **kw)
        if len(r) != 1:
            return float('nan')
        try:
            vals.append(float(r[0][key]))
        except ValueError:
            vals.append(float('nan'))
    return float(np.mean(vals)) if vals else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', nargs='+', default=list(D.VARIANTS))
    ap.add_argument('--csv', required=True)
    ap.add_argument('--means', default='')
    a = ap.parse_args()
    rows, cov, aud, seqs = load(a.variants)
    keys = list(rows[0].keys()) if rows else []
    Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
    with open(a.csv, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    if a.means:
        combos = sorted({(r['variant'], r['setting'], r['subset'], r['domain'], r['coef']) for r in rows})
        with open(a.means, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['variant', 'setting', 'subset', 'domain', 'coef', 'n_seq', 'abs_rel', 'delta1', 'abs_rel_post',
                        'delta1_post', 'tae', 'tae_unmasked', 'static_jitter'])
            for v, st, sub, dom, co in combos:
                kw = dict(setting=st, subset=sub, domain=dom, coef=co)
                w.writerow([v, st, sub, dom, co, len(seqs[v])] +
                           [dmean(rows, v, seqs[v], k, **kw) for k in ('abs_rel', 'delta1', 'abs_rel_post', 'delta1_post',
                                                                       'tae', 'tae_unmasked', 'static_jitter')])


if __name__ == '__main__':
    main()
