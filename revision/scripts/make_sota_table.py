"""Comparison table with representative methods (protocol of the main comparison), panel (a) of Table 9.

Rows, grouped by the supervision they use:
  labeled pixels only:  SVM and RF (sota_cpu_baselines.py); S2ENet trained on the labeled seeds with the PGPL schedule
                        (baseline_launcher.py seeds_only runs); GLT-Net, ExViT and CALC re-run from their released
                        code (electronics_revision/sota_networks);
  labeled + unlabeled support pixels: UACL and PGS2Net re-run from their released code; PGPL and C-EPG (the runs
                        behind the main comparison table).
MUUFL: confirmation splits, model seeds 2026/1337/3407 averaged within split; Trento: splits, seed 2026.
Re-run methods count only runs produced by the current adapter code (code_sha256); a method with missing runs is
printed as missing and shown as '--'.
Writes manuscript/Electronics_Overleaf/tables/tsota.tex (or $SOTA_TABLE_OUT) and results/sota/sota_summary.csv;
prints the paired differences of C-EPG to every method (95% t-interval over splits, splits won).
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / 'results' / 'experiments'
SOTA = ROOT / 'electronics_revision' / 'results' / 'sota'
NETS = ROOT / 'electronics_revision' / 'sota_networks'
TAB = Path(os.environ.get('SOTA_TABLE_OUT', ROOT / 'electronics_revision' / 'manuscript' / 'Electronics_Overleaf'
                          / 'tables' / 'tsota.tex'))
SPLITS = {'MUUFL': [31415, 27182, 16180, 57721, 86753], 'Trento': [42, 123, 2021, 3407, 9999]}
SEEDS = {'MUUFL': [2026, 1337, 3407], 'Trento': [2026]}
GROUPS = [
    ('Trained on the labeled pixels only', [
        ('SVM', 'SVM (RBF kernel)'),
        ('RF', 'Random Forest'),
        ('S2ENet', 'S$^2$ENet~\\citep{fang2021s2enet}'),
        ('net:glt_net', 'GLT-Net~\\citep{ding2022global}'),
        ('net:exvit', 'ExViT~\\citep{yao2023extended}'),
        ('net:calc', 'CALC~\\citep{lu2023coupled}'),
    ]),
    ('Trained on the labeled pixels and the unlabeled support domain', [
        ('net:uacl', 'UACL~\\citep{ding2024uncertainty}'),
        ('net:pgs2net_aligned', 'PGS$^2$Net~\\citep{wang2025pseudo}'),
        ('PGPL', 'PGPL~\\citep{zhang2026seed} (independent selection)'),
        ('C-EPG', 'C-EPG (this work)'),
    ]),
]
METHODS = [m for _, rows in GROUPS for m in rows]
EXPECTED = {('MUUFL', 'PGPL'): 56.25, ('MUUFL', 'C-EPG'): 64.20, ('Trento', 'PGPL'): 93.20, ('Trento', 'C-EPG'): 97.99,
            ('MUUFL', 'S2ENet'): 62.74, ('Trento', 'S2ENet'): 96.20}


def summary(name, ds):
    p = EXP / name / ds / 'summary.json'
    if not p.exists():
        return None
    s = json.loads(p.read_text(encoding='utf-8'))
    return dict(OA=100 * s['oa'], AA=100 * s['aa'], kappa=100 * s['kappa'])


def run_name(ds, method, seed, split):
    if method == 'S2ENet':
        return f'elec_sota_{ds.lower()}_seeds_only_m{seed}_split{split}'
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


_code_sha = None


def net_run(method, ds, seed, split):
    """One re-run of a published method, only if produced by the current adapter code."""
    global _code_sha
    if _code_sha is None:
        sys.path.insert(0, str(NETS))
        import run_baselines  # noqa: E402
        _code_sha = run_baselines.code_sha
    p = SOTA / 'networks' / method / f'{ds}_split{split}_m{seed}.json'
    if not p.exists():
        return None
    r = json.loads(p.read_text(encoding='utf-8'))
    if r.get('smoke') or r.get('code_sha256') != _code_sha(method):
        return None
    return dict(OA=r['OA'], AA=r['AA'], kappa=r['kappa'])


def per_split(ds, method, cpu):
    vals = {}
    for split in SPLITS[ds]:
        runs = []
        for seed in SEEDS[ds]:
            if method in ('SVM', 'RF'):
                r = cpu.get((ds, method, seed, split))
            elif method.startswith('net:'):
                r = net_run(method[4:], ds, seed, split)
            else:
                r = summary(run_name(ds, method, seed, split), ds)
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
    best = {}
    for ds in SPLITS:
        for met in ('OA', 'AA', 'kappa'):
            means = {m: np.mean([v[met] for v in res[(ds, m)].values()]) for m, _ in METHODS if res[(ds, m)]}
            best[(ds, met)] = max(means, key=means.get)
    out_csv = SOTA / 'sota_summary.csv'
    with open(out_csv, 'w', newline='', encoding='utf-8') as fh:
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
            print(f'  {ds:6s} {m:20s} {mu:+6.2f} [{lo:+6.2f}, {hi:+6.2f}] {sum(x > 0 for x in d)}/5')
    lines = ['\\begin{tabular}{lcccccc}', '\\toprule',
             ' & \\multicolumn{3}{c}{MUUFL (2 labeled pixels per class)} & \\multicolumn{3}{c}{Trento (5 labeled pixels per class)} \\\\',
             '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}', 'Method & OA (\\%) & AA (\\%) & $\\kappa{\\times}100$ & OA (\\%) & AA (\\%) & $\\kappa{\\times}100$ \\\\',
             '\\midrule']
    for group, rows in GROUPS:
        lines.append(f'\\multicolumn{{7}}{{l}}{{\\emph{{{group}}}}} \\\\')
        for m, label in rows:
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
