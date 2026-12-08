"""Summarize the re-run published methods in the aggregation of Table 9 (panel a).

MUUFL: the three model seeds are averaged within each split; Trento: one model seed. Mean and standard deviation
(ddof=1) over the five splits, plus the paired OA difference of C-EPG to each method (95% t-interval over splits,
splits won), using the C-EPG runs of the main comparison (scripts/make_sota_table.py).
Writes electronics_revision/results/sota/networks_summary.csv. Incomplete methods are listed, never averaged.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import common  # noqa: E402
import make_sota_table as mst  # noqa: E402
import run_baselines as rb  # noqa: E402

# methods reported in Table 9, panel (a); see README.md
ORDER = ['glt_net', 'exvit', 'calc', 'uacl', 'pgs2net_aligned']


def per_split(method, ds):
    vals = {}
    for split in mst.SPLITS[ds]:
        runs = []
        for seed in mst.SEEDS[ds]:
            p = common.run_path(method, ds, split, seed)
            if not p.exists():
                return None
            r = json.loads(p.read_text(encoding='utf-8'))
            assert not r['smoke'] and r['split'] == split and r['seed'] == seed
            if r.get('code_sha256') != rb.code_sha(method):
                return None  # produced by older adapter code: not counted
            runs.append(r)
        vals[split] = {k: float(np.mean([r[k] for r in runs])) for k in ('OA', 'AA', 'kappa')}
    return vals


def main():
    cpu = mst.cpu_rows()
    cepg = {ds: mst.per_split(ds, 'C-EPG', cpu) for ds in mst.SPLITS}
    rows = []
    for m in ORDER:
        for ds in mst.SPLITS:
            v = per_split(m, ds)
            if v is None:
                done = sum(common.run_path(m, ds, s, seed).exists() for s in mst.SPLITS[ds] for seed in mst.SEEDS[ds])
                print(f'{m:11s} {ds:6s} incomplete ({done}/{len(mst.SPLITS[ds]) * len(mst.SEEDS[ds])} runs)')
                continue
            out = {}
            for met in ('OA', 'AA', 'kappa'):
                x = [v[s][met] for s in mst.SPLITS[ds]]
                out[met] = (np.mean(x), np.std(x, ddof=1))
                rows.append([ds, m, met, f'{np.mean(x):.4f}', f'{np.std(x, ddof=1):.4f}'] + [f'{y:.4f}' for y in x])
            d = [cepg[ds][s]['OA'] - v[s]['OA'] for s in mst.SPLITS[ds]]
            mu, lo, hi = mst.tci(d)
            print(f'{m:11s} {ds:6s} OA {out["OA"][0]:6.2f} +- {out["OA"][1]:5.2f}  AA {out["AA"][0]:6.2f}  '
                  f'kappa {out["kappa"][0]:6.2f} | C-EPG minus method {mu:+6.2f} [{lo:+6.2f}, {hi:+6.2f}] '
                  f'{sum(x > 0 for x in d)}/5')
    out = common.RESULTS.parent / 'networks_summary.csv'
    with open(out, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh, lineterminator='\n')
        w.writerow(['dataset', 'method', 'metric', 'mean', 'sd_over_splits'] + [f'split_{s}' for s in range(5)])
        w.writerows(rows)
    print('wrote', out)


if __name__ == '__main__':
    main()
