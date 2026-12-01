"""R1.5: purity gain versus OA gain of competitive assignment, adding the retrained modality-weight settings.

Pairs (competitive minus independent selection, same split and budget):
  panel (a) of Figure S1  20 pairs: MUUFL development and Trento splits, rho in {5%, 10%}, lambda = 0.04, model seed
                          2026 (results/purity_oa_pairs.csv, rule pre_admission_competitive)
  modality weight         30 pairs: the same ten splits, rho = 10%, lambda in {0.01, 0.25, 1}, model seed 2026, both
                          arms retrained in one pipeline (results/gpu/analysis/g2_lambda.csv, initial-pool purity and OA)
The lambda = 0.04 rows of g2_lambda.csv repeat the rho = 10% settings of panel (a) and are not added again.
Pearson r with a 95% interval from Fisher's z, and Spearman correlation. The figure is not changed.

Output: electronics_revision/results/purity_oa_with_lambda.json
Usage: python -I electronics_revision/scripts/purity_oa_with_lambda.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RES = Path(__file__).resolve().parents[1] / 'results'


def corr(x: np.ndarray, y: np.ndarray) -> dict:
    r, p = stats.pearsonr(x, y)
    z, se = np.arctanh(r), 1 / np.sqrt(len(x) - 3)
    rho, ps = stats.spearmanr(x, y)
    return dict(n=int(len(x)), pearson_r=float(r), pearson_ci95=[float(np.tanh(z - 1.959964 * se)),
                float(np.tanh(z + 1.959964 * se))], pearson_p=float(p), spearman_rho=float(rho), spearman_p=float(ps))


def main() -> None:
    a = pd.read_csv(RES / 'purity_oa_pairs.csv')
    a = a[a.rule == 'pre_admission_competitive'][['dataset', 'split', 'rho', 'd_purity', 'd_OA']].assign(lam=0.04)
    assert len(a) == 20
    g = pd.read_csv(RES / 'gpu' / 'analysis' / 'g2_lambda.csv')
    g = g[g.lam.isin([0.01, 0.25, 1.0])]
    w = g.pivot_table(index=['dataset', 'split', 'lam'], columns='method', values=['init_purity', 'OA'])
    lam = pd.DataFrame({
        'd_purity': w[('init_purity', 'pre_admission_competitive')] - w[('init_purity', 'independent')],
        'd_OA': w[('OA', 'pre_admission_competitive')] - w[('OA', 'independent')],
    }).reset_index().assign(rho=0.1)
    assert len(lam) == 30
    both = pd.concat([a, lam], ignore_index=True)
    out = {
        'panel_a_competitive': corr(a.d_purity.values, a.d_OA.values),
        'lambda_pairs_only': corr(lam.d_purity.values, lam.d_OA.values),
        'panel_a_plus_lambda': corr(both.d_purity.values, both.d_OA.values),
    }
    for ds in ('MUUFL', 'Trento'):
        x = a[a.dataset == ds]
        out[f'panel_a_{ds}'] = corr(x.d_purity.values, x.d_OA.values)
    (RES / 'purity_oa_with_lambda.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
    for k, v in out.items():
        print(k, v['n'], round(v['pearson_r'], 2), [round(c, 2) for c in v['pearson_ci95']], round(v['spearman_rho'], 2))


if __name__ == '__main__':
    main()
