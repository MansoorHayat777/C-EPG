"""Tables S12 and S13 of Supplementary File S2 (Sections S9 and S10), generated from the CPU analysis records.

  S12  supplement/tables/ts_lambda.tex     initial-pool purity of independent selection and competitive assignment over
                                           eleven values of the modality weight lambda, rho = 10% (results/pools.csv,
                                           analyses 'default' and 'lambda'); paired difference with a 95% t-interval
                                           over the five splits of each dataset, computed before rounding
  S13  supplement/tables/ts_contested.tex  contested candidates per class before admission (results/classwise.csv,
                                           rows without rho/rule), sums over the five splits of each dataset

Usage: python -I electronics_revision/scripts/make_supplement_s9_s10_tables.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REV = Path(__file__).resolve().parents[1]
RES = REV / 'results'
TAB = REV / 'manuscript' / 'Electronics_Overleaf' / 'supplement' / 'tables'

LAMBDAS = ['0', '0.01', '0.04', '0.1', '0.25', '0.5', '1', '2', '4', '10', 'inf']
LAMBDA_LABEL = {'0': '0 (spectral only)', '0.04': '0.04 (default)', 'inf': '$\\infty$ (elevation only)'}
CLASSES = {
    'MUUFL': ['Trees', 'Mostly grass', 'Mixed ground surface', 'Dirt and sand', 'Road', 'Water', 'Building shadow',
              'Building', 'Sidewalk', 'Yellow curb', 'Cloth panels'],
    'Trento': ['Apple trees', 'Buildings', 'Ground', 'Wood', 'Vineyard', 'Roads'],
}


def signed(x: float, nd: int = 1) -> str:
    s = f'{x:+.{nd}f}'
    return ('$-$' if s[0] == '-' else '$+$') + s[1:]


def paired(a: np.ndarray, b: np.ndarray):
    d = a - b
    m = d.mean()
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return m, m - h, m + h


def lambda_table() -> str:
    p = pd.read_csv(RES / 'pools.csv')
    p = p[(p.rho == 0.1) & p.analysis.isin(['default', 'lambda']) & p.rule.isin(['independent', 'competitive'])]
    p = p.assign(lam=p.variant.str.replace('lambda=', '', regex=False))
    lines = ['\\begin{tabular}{llccc}', '\\toprule',
             ' & & \\multicolumn{3}{c}{Purity of the initial pool (\\%)} \\\\', '\\cmidrule(l){3-5}',
             'Dataset & $\\lambda$ & Independent & Competitive & Comp.\\ $-$ ind.\\ (pp) \\\\', '\\midrule']
    for di, ds in enumerate(('MUUFL', 'Trento')):
        if di:
            lines.append('\\midrule')
        for li, lam in enumerate(LAMBDAS):
            x = p[(p.dataset == ds) & (p.lam == lam)]
            ind = x[x.rule == 'independent'].drop_duplicates('split').set_index('split').purity.sort_index() * 100
            com = x[x.rule == 'competitive'].drop_duplicates('split').set_index('split').purity.sort_index() * 100
            assert len(ind) == 5 and len(com) == 5 and (ind.index == com.index).all(), (ds, lam)
            m, lo, hi = paired(com.values, ind.values)
            lines.append(f'{ds if li == 0 else ""} & {LAMBDA_LABEL.get(lam, lam)} & {ind.mean():.1f} & {com.mean():.1f} & '
                         f'{signed(m)} [{signed(lo)}, {signed(hi)}] \\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    return '\n'.join(lines) + '\n'


def fmt(n: float) -> str:
    return f'{int(round(n)):,}'.replace(',', '{,}')


def contested_table() -> str:
    c = pd.read_csv(RES / 'classwise.csv')
    c = c[c.rho.isna() & c.rule.isna()]
    cols = ['candidates', 'contested', 'contested_won', 'contested_won_true', 'contested_lost', 'contested_lost_true']
    lines = ['\\begin{tabular}{llrrrrrr}', '\\toprule',
             ' & & & & \\multicolumn{2}{c}{Won} & \\multicolumn{2}{c}{Lost} \\\\',
             '\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}',
             'Dataset & Class & Candidates & Contested & Total & Own class & Total & Own class \\\\',
             '\\midrule']
    for di, ds in enumerate(('MUUFL', 'Trento')):
        if di:
            lines.append('\\midrule')
        x = c[c.dataset == ds]
        assert x.split.nunique() == 5, ds
        g = x.groupby('class')[cols].sum()
        assert len(g) == len(CLASSES[ds])
        assert (g.contested_won + g.contested_lost == g.contested).all()
        for ci, (k, r) in enumerate(g.sort_index().iterrows()):
            lines.append(f'{ds if ci == 0 else ""} & {CLASSES[ds][int(k) - 1]} & ' + ' & '.join(fmt(r[v]) for v in cols) + ' \\\\')
        t = g.sum()
        lines.append('\\cmidrule(lr){2-8}')
        lines.append(' & All classes & ' + ' & '.join(fmt(t[v]) for v in cols) + ' \\\\')
        print(ds, {v: int(t[v]) for v in cols},
              f'lost on other classes: {int(t.contested_lost - t.contested_lost_true)} of {int(t.contested_lost)} '
              f'({100 * (t.contested_lost - t.contested_lost_true) / t.contested_lost:.1f}%)')
    lines += ['\\bottomrule', '\\end{tabular}']
    return '\n'.join(lines) + '\n'


def main() -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / 'ts_lambda.tex').write_text(lambda_table(), encoding='utf-8')
    (TAB / 'ts_contested.tex').write_text(contested_table(), encoding='utf-8')
    print('wrote', TAB / 'ts_lambda.tex', TAB / 'ts_contested.tex')


if __name__ == '__main__':
    main()
