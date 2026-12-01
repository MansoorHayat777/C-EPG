"""Overlap-regime analysis from existing outputs (no training).

1. Pool agreement: how many admitted (pixel, label) pairs differ between independent per-class selection and
   competitive assignment, per split, from the saved epg_labels.npy of the matched runs.
2. Overlap statistic Omega per split (multi-claimed / claimed instances) versus the competition effect on OA.
3. Variance decomposition of the paired MUUFL differences into within-split (model seed) and between-split parts.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
EXP = ROOT / 'results' / 'experiments'
OUT = ROOT / 'paper_assets' / 'analysis'
SPLITS = [42, 123, 2021, 3407, 9999]
NAMES = {
    'MUUFL': {('ind', 10): 'muufl_inductive_v1_pgpl_baseline', ('ind', 5): 'muufl_inductive_v1_epg_topk_005',
              ('comp', 10): 'muufl_inductive_v1_competitive_epg_topk_010', ('comp', 5): 'muufl_inductive_v1_competitive_epg_topk_005'},
    'Trento': {('ind', 10): 'trento_inductive_v1_pgpl_baseline', ('ind', 5): 'trento_inductive_v1_epg_topk_005',
               ('comp', 10): 'trento_inductive_v1_competitive_epg_topk_010', ('comp', 5): 'trento_inductive_v1_competitive_epg'},
}


def labels(ds, key, split):
    return np.load(EXP / f'{NAMES[ds][key]}_split{split}' / ds / 'epg_labels.npy')


def oa(ds, key, split):
    return json.loads((EXP / f'{NAMES[ds][key]}_split{split}' / ds / 'summary.json').read_text())['oa'] * 100


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    conflict = list(csv.DictReader(open(OUT / 'conflict_statistics.csv', encoding='utf-8')))
    rows = []
    for ds in ('MUUFL', 'Trento'):
        for split in SPLITS:
            c = [r for r in conflict if r['dataset'] == ds and int(r['split']) == split and r['topk'] == '0.1' and r['mode'] == 'independent'][0]
            omega = 100 * int(c['gate_multi_class_pixels']) / int(c['gate_pass_pixels'])
            row = {'dataset': ds, 'split': split, 'omega_pct': omega, 'multi_claimed': int(c['gate_multi_class_pixels'])}
            for rho in (10, 5):
                a, b = labels(ds, ('ind', rho), split), labels(ds, ('comp', rho), split)
                sa, sb = a > 0, b > 0
                same = int(((a == b) & sa & sb).sum())
                union = int((sa | sb).sum())
                row[f'pool_ind_{rho}'] = int(sa.sum())
                row[f'pool_comp_{rho}'] = int(sb.sum())
                row[f'agree_{rho}'] = same / union
                row[f'delta_oa_{rho}'] = oa(ds, ('comp', rho), split) - oa(ds, ('ind', rho), split)
            rows.append(row)
    with (OUT / 'overlap_regime.csv').open('w', newline='', encoding='utf-8') as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['dataset']:7s} {r['split']:5d} Omega={r['omega_pct']:5.2f}% multi={r['multi_claimed']:6d} "
              f"agree10={r['agree_10']:.3f} agree5={r['agree_5']:.3f} dOA10={r['delta_oa_10']:+.2f} dOA5={r['delta_oa_5']:+.2f}")
    for ds in ('MUUFL', 'Trento'):
        rs = [r for r in rows if r['dataset'] == ds]
        for rho in (10, 5):
            rho_s, p = spearmanr([r['omega_pct'] for r in rs], [r[f'delta_oa_{rho}'] for r in rs])
            print(f'{ds} Spearman(Omega, dOA at rho={rho}%) = {rho_s:+.2f} (p={p:.2f}, n=5)')

    paired = list(csv.DictReader(open(ROOT / 'paper_assets' / 'figure3_quantitative_results' / 'paired_results.csv', encoding='utf-8')))
    key = {}
    for r in paired:
        if r['dataset'] == 'MUUFL':
            key.setdefault((int(r['split']), int(r['model_seed'])), {})[r['method']] = float(r['oa']) * 100
    diffs = {k: v['C-EPG'] - v['PGPL'] for k, v in key.items()}
    splits = sorted({k[0] for k in diffs})
    within = [np.std([diffs[(s, m)] for (s2, m) in diffs if s2 == s], ddof=1) for s in splits]
    means = [np.mean([diffs[(s, m)] for (s2, m) in diffs if s2 == s]) for s in splits]
    print(f'MUUFL paired diffs: mean within-split SD across model seeds = {np.mean(within):.2f} pp; '
          f'SD of split means (between-split) = {np.std(means, ddof=1):.2f} pp')


if __name__ == '__main__':
    main()
