"""Comparison table for reviewer comment 2.8 (protocol of the main comparison).

Rows: SVM and RF on the labeled seeds (sota_cpu_baselines.py), PGPL and C-EPG (the runs behind the main
comparison table).
MUUFL: confirmation splits, model seeds 2026/1337/3407 averaged within split; Trento: splits, seed 2026.
Writes manuscript/Electronics_Overleaf/tables/tsota.tex and results/sota/sota_summary.csv; prints the paired
differences of C-EPG to every method (95% t-interval over splits).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / 'results' / 'experiments'
SOTA = ROOT / 'electronics_revision' / 'results' / 'sota'
TAB = ROOT / 'electronics_revision' / 'manuscript' / 'Electronics_Overleaf' / 'tables' / 'tsota.tex'
SPLITS = {'MUUFL': [31415, 27182, 16180, 57721, 86753], 'Trento': [42, 123, 2021, 3407, 9999]}
SEEDS = {'MUUFL': [2026, 1337, 3407], 'Trento': [2026]}
METHODS = [('SVM', 'SVM (RBF kernel) on labeled pixels'), ('RF', 'Random Forest on labeled pixels'),
           ('PGPL', 'PGPL (independent selection)'), ('C-EPG', 'C-EPG (this work)')]
EXPECTED = {('MUUFL', 'PGPL'): 56.25, ('MUUFL', 'C-EPG'): 64.20, ('Trento', 'PGPL'): 93.20, ('Trento', 'C-EPG'): 97.99}


def summary(name, ds):
    p = EXP / name / ds / 'summary.json'
    if not p.exists():
        return None
    s = json.loads(p.read_text(encoding='utf-8'))
    return dict(OA=100 * s['oa'], AA=100 * s['aa'], kappa=100 * s['kappa'])


def run_name(ds, method, seed, split):
    if method in ('seeds_only', 'self_training'):
        return f'elec_sota_{ds.lower()}_{method}_m{seed}_split{split}'
    if ds == 'MUUFL':
        base = {'PGPL': 'pgpl', 'C-EPG': 'competitive_epg'}[method]
        if seed == 2026:
            base = {'PGPL': 'pgpl_baseline', 'C-EPG': 'competitive_epg'}[method]
            return f'muufl_inductive_v1_confirmation_{base}_split{split}'
        return f'muufl_inductive_v1_confirmation_{base}_seed{seed}_split{split}'
    base = {'PGPL': 'pgpl_baseline', 'C-EPG': 'competitive_epg'}[method]
    return f'trento_inductive_v1_{base}_split{split}'


def cpu_rows():
    out = {}
    p = SOTA / 'cpu_baselines.csv'
    for r in csv.DictReader(open(p, encoding='utf-8')):
        out[(r['dataset'], r['method'], int(r['seed']), int(r['split']))] = dict(
            OA=float(r['OA']), AA=float(r['AA']), kappa=float(r['kappa']))
    return out


def validated(name):
    m = SOTA / 'manifests' / f'{name}.json'
    return m.exists() and json.loads(m.read_text(encoding='utf-8')).get('status') == 'VALIDATED'


def per_split(ds, method, cpu):
    vals = {}
    for split in SPLITS[ds]:
        runs = []
        for seed in SEEDS[ds]:
            if method in ('SVM', 'RF'):
                r = cpu.get((ds, method, seed, split))
            else:
                name = run_name(ds, method, seed, split)
                r = summary(name, ds) if (method not in ('seeds_only', 'self_training') or validated(name)) else None
            if r is None:
                return None
            runs.append(r)
        vals[split] = {k: float(np.mean([r[k] for r in runs])) for k in ('OA', 'AA', 'kappa')}
    return vals


def tci(d):
    d = np.asarray(d, float)
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), d.mean() - h, d.mean() + h


def main():
    cpu = cpu_rows()
    res = {(ds, m): per_split(ds, m, cpu) for ds in SPLITS for m, _ in METHODS}
    missing = [k for k, v in res.items() if v is None]
    for (ds, m), exp in EXPECTED.items():
        got = np.mean([v['OA'] for v in res[(ds, m)].values()])
        assert abs(got - exp) < 0.006, f'{ds} {m}: {got:.2f} != main table {exp}'
    rows, best = [], {}
    for ds in SPLITS:
        for met in ('OA', 'AA', 'kappa'):
            means = {m: np.mean([v[met] for v in res[(ds, m)].values()]) for m, _ in METHODS if res[(ds, m)]}
            best[(ds, met)] = max(means, key=means.get)
    with open(SOTA / 'sota_summary.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh, lineterminator='\n')
        w.writerow(['dataset', 'method', 'metric', 'mean', 'sd_over_splits'] + [f'split_{s}' for s in range(5)])
        for ds in SPLITS:
            for m, _ in METHODS:
                if not res[(ds, m)]:
                    continue
                for met in ('OA', 'AA', 'kappa'):
                    v = [res[(ds, m)][s][met] for s in SPLITS[ds]]
                    w.writerow([ds, m, met, f'{np.mean(v):.4f}', f'{np.std(v, ddof=1):.4f}'] + [f'{x:.4f}' for x in v])
    print('Paired difference C-EPG minus method (OA, pp, 95% t-interval over splits, splits won):')
    for ds in SPLITS:
        for m, _ in METHODS:
            if m == 'C-EPG' or not res[(ds, m)]:
                continue
            d = [res[(ds, 'C-EPG')][s]['OA'] - res[(ds, m)][s]['OA'] for s in SPLITS[ds]]
            mu, lo, hi = tci(d)
            print(f'  {ds:6s} {m:14s} {mu:+6.2f} [{lo:+6.2f}, {hi:+6.2f}] {sum(x > 0 for x in d)}/5')
    lines = ['\\begin{tabular}{lcccccc}', '\\toprule',
             ' & \\multicolumn{3}{c}{MUUFL (2 labeled pixels per class)} & \\multicolumn{3}{c}{Trento (5 labeled pixels per class)} \\\\',
             '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}', 'Method & OA (\\%) & AA (\\%) & $\\kappa{\\times}100$ & OA (\\%) & AA (\\%) & $\\kappa{\\times}100$ \\\\',
             '\\midrule']
    for m, label in METHODS:
        cells = [label]
        for ds in SPLITS:
            for met in ('OA', 'AA', 'kappa'):
                if not res[(ds, m)]:
                    cells.append('--')
                    continue
                v = [res[(ds, m)][s][met] for s in SPLITS[ds]]
                txt = f'{np.mean(v):.2f} $\\pm$ {np.std(v, ddof=1):.2f}'
                cells.append(f'\\textbf{{{txt}}}' if best[(ds, met)] == m else txt)
        lines.append(' & '.join(cells) + ' \\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    TAB.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('wrote', TAB, '| missing:', missing or 'none')


if __name__ == '__main__':
    main()
