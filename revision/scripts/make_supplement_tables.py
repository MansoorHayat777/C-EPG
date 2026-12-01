"""Supplementary tables for reviewer comments R1.1 (tie-breaking), R3.4 (joint multimodal
reference) and R3.5 (class-dependent cost normalisation).

Reads electronics_revision/results/pools.csv and ties.csv (written by cpu_reviewer_analyses.py),
recomputes every number with the arithmetic of summarize_cpu_analyses.py, checks each one
against electronics_revision/results/SUMMARY.md (aborts on any mismatch), and writes the
tabular bodies (booktabs, no table environment) to
  manuscript/Electronics_Overleaf/supplement/tables/ts_ties.tex
  manuscript/Electronics_Overleaf/supplement/tables/ts_joint.tex
  manuscript/Electronics_Overleaf/supplement/tables/ts_norm.tex
It also prints the summary figures quoted in the captions.

Usage: python electronics_revision/scripts/make_supplement_tables.py
"""
from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

REV = Path(__file__).resolve().parents[1]
RES = REV / 'results'
OUT = REV / 'manuscript' / 'Electronics_Overleaf' / 'supplement' / 'tables'

DATASETS = ('MUUFL', 'Trento')
RHOS = ('0.05', '0.1')
QS = ('0.0', '0.01', '0.05', '0.1', '0.25')
TIE_RULES = ('smaller_index', 'larger_index', 'random', 'secondary_sam', 'abstain')
JOINT = ('gate=independent,cost=joint', 'gate=joint,cost=joint')
NORMS = ('norm=median', 'norm=zscore', 'norm=percentile')
RULES = ('independent', 'competitive')


# ----------------------------------------------------------------------------- arithmetic
# Identical to summarize_cpu_analyses.py so that every value equals SUMMARY.md.
def tci(d):
    d = np.asarray(d, float)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    h = stats.t.ppf(0.975, len(d) - 1) * se
    return m, m - h, m + h


def fmt_md(m, lo, hi, nd=2):
    return f'{m:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]'


def val(r, f):
    return float(r[f]) * (100 if f == 'purity' else 1)


def load():
    rows = list(csv.DictReader(open(RES / 'pools.csv', encoding='utf-8')))
    g = defaultdict(dict)
    for r in rows:
        g[(r['dataset'], r['rho'], r['analysis'], r['variant'], r['rule'])][int(r['split'])] = r
    ties = list(csv.DictReader(open(RES / 'ties.csv', encoding='utf-8')))
    return g, ties


def tie_cells(g):
    """(ds, rho, q, rule) -> dict(tied, pool, purity, changed, rf, d=(m, lo, hi))."""
    out = {}
    for ds in DATASETS:
        for rho in RHOS:
            base = g[(ds, rho, 'default', 'lambda=0.04', 'competitive')]
            for q in QS:
                for rule in TIE_RULES:
                    if rule == 'random':
                        reps = [g[(ds, rho, 'tie_break', f'q={q}', f'random_{i}')] for i in range(3)]
                        sp = sorted(set.intersection(*[set(x) for x in reps]))
                        get = lambda f, s, reps=reps: np.mean([val(x[s], f) for x in reps])
                    else:
                        x = g[(ds, rho, 'tie_break', f'q={q}', rule)]
                        sp = sorted(x)
                        get = lambda f, s, x=x: val(x[s], f)
                    assert sp == sorted(base), (ds, rho, q, rule)
                    d = [get('RF_OA', s) - val(base[s], 'RF_OA') for s in sp]
                    out[(ds, rho, q, rule)] = dict(
                        tied=np.mean([get('n_tied_instances', s) for s in sp]),
                        pool=np.mean([get('pool_size', s) for s in sp]),
                        purity=np.mean([get('purity', s) for s in sp]),
                        changed=np.mean([get('pairs_changed_vs_ref', s) for s in sp]),
                        rf=np.mean([get('RF_OA', s) for s in sp]),
                        d=tci(d))
    return out


def variant_cells(g, analysis, variants, rules):
    """(ds, rho, variant, rule) -> dict(pool, purity, dp, changed, rf, d); variant 'default' = submitted."""
    out = {}
    for ds in DATASETS:
        for rho in RHOS:
            for rule in rules:
                base = g[(ds, rho, 'default', 'lambda=0.04', rule)]
                sp = sorted(base)
                out[(ds, rho, 'default', rule)] = dict(
                    pool=np.mean([val(base[s], 'pool_size') for s in sp]),
                    purity=np.mean([val(base[s], 'purity') for s in sp]),
                    rf=np.mean([val(base[s], 'RF_OA') for s in sp]), dp=None, d=None, changed=0.0)
                for v in variants:
                    x = g[(ds, rho, analysis, v, rule)]
                    sp = sorted(x)
                    assert sp == sorted(base), (ds, rho, v, rule)
                    dp = [val(x[s], 'purity') - val(base[s], 'purity') for s in sp]
                    d = [val(x[s], 'RF_OA') - val(base[s], 'RF_OA') for s in sp]
                    out[(ds, rho, v, rule)] = dict(
                        pool=np.mean([val(x[s], 'pool_size') for s in sp]),
                        purity=np.mean([val(x[s], 'purity') for s in sp]),
                        dp=tci(dp),
                        changed=np.mean([val(x[s], 'pairs_changed_vs_ref') for s in sp]),
                        rf=np.mean([val(x[s], 'RF_OA') for s in sp]),
                        d=tci(d))
    return out


# ----------------------------------------------------------------------------- SUMMARY.md check
def summary_section(title_prefix):
    text = (RES / 'SUMMARY.md').read_text(encoding='utf-8')
    sec = re.split(r'\n(?=## )', text)
    body = next(s for s in sec if s.lstrip().startswith('## ' + title_prefix))
    rows = []
    for line in body.splitlines():
        if line.startswith('| ') and not line.startswith('| Dataset') and not line.startswith('|---'):
            rows.append([c.strip() for c in line.strip().strip('|').split('|')])
    return rows


def check_summary(ties, joint, norm):
    n = 0
    for ds, rho, q, rule, tied, pool, pur, changed, rf, drf in summary_section('R1.1'):
        c = ties[(ds, rho, q, rule)]
        mine = [f'{c["tied"]:.0f}', f'{c["pool"]:.0f}', f'{c["purity"]:.2f}', f'{c["changed"]:.0f}',
                f'{c["rf"]:.2f}', fmt_md(*c['d'])]
        assert mine == [tied, pool, pur, changed, rf, drf], (ds, rho, q, rule, mine)
        n += 1
    assert n == len(ties) == 100, n
    for prefix, cells, expect in (('R3.4', joint, 16), ('R3.5', norm, 12)):
        k = 0
        for ds, rho, v, rule, pool, pur, dpur, changed, rf, drf in summary_section(prefix):
            c = cells[(ds, rho, v, rule)]
            mine = [f'{c["pool"]:.0f}', f'{c["purity"]:.2f}', fmt_md(*c['dp']), f'{c["changed"]:.0f}',
                    f'{c["rf"]:.2f}', fmt_md(*c['d'])]
            assert mine == [pool, pur, dpur, changed, rf, drf], (prefix, ds, rho, v, rule, mine)
            k += 1
        assert k == expect == sum(1 for key in cells if key[2] != 'default'), (prefix, k)
    # The submitted (default) values that appear as reference rows: R1.2 pool-balance section.
    k = 0
    for ds, rho, rule, pool, pur, *_rest, rf in summary_section('R1.2 Pool balance'):
        if rule in RULES:
            c = joint[(ds, rho, 'default', rule)]
            assert [f'{c["pool"]:.0f}', f'{c["purity"]:.2f}', f'{c["rf"]:.2f}'] == [pool, pur, rf], (ds, rho, rule)
            if rule == 'competitive':
                c2 = norm[(ds, rho, 'default', rule)]
                assert [f'{c2["purity"]:.2f}', f'{c2["rf"]:.2f}'] == [pur, rf]
            k += 1
    assert k == 8, k
    return n


# ----------------------------------------------------------------------------- LaTeX formatting
def sgn(x, nd=2):
    s = f'{abs(x):.{nd}f}'
    if float(s) == 0:
        return s
    return f'$+${s}' if x > 0 else f'$-${s}'


def ci(t, nd=2):
    m, lo, hi = t
    return f'{sgn(m, nd)} [{sgn(lo, nd)}, {sgn(hi, nd)}]'


def num(v):
    return f'{v:,.0f}'.replace(',', '{,}')


def hc(*lines, align='c'):
    """Multi-line header cell without extra packages."""
    return '\\begin{tabular}[b]{@{}' + align + '@{}}' + '\\\\'.join(lines) + '\\end{tabular}'


RHO_TEX = {'0.05': '5\\%', '0.1': '10\\%'}
Q_TEX = {'0.0': '0', '0.01': '0.01', '0.05': '0.05', '0.1': '0.10', '0.25': '0.25'}


def write(name, lines):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return OUT / name


def table_ties(c):
    rows = []
    for ds in DATASETS:
        for rho in RHOS:
            rows.append(group_row(ds, rho, 9))
            for q in QS:
                cells = [c[(ds, rho, q, r)] for r in TIE_RULES]
                lead = [Q_TEX[q], num(cells[0]['tied'])]
                if q == '0.0':
                    assert all(x['tied'] == 0 and x['changed'] == 0 for x in cells)
                    assert len({f'{x["purity"]:.2f}' for x in cells}) == 1
                    assert len({f'{x["pool"]:.0f}' for x in cells}) == 1
                    body = [f'\\multicolumn{{5}}{{c}}{{{cells[0]["purity"]:.2f} for all five rules '
                            f'(identical pools of {num(cells[0]["pool"])})}}', '0', '0.00']
                else:
                    ch = [f'{x["changed"]:.0f}' for x in cells]
                    lo, hi = min(ch, key=int), max(ch, key=int)
                    ds_ = [x['d'][0] for x in cells]
                    body = ([f'{x["purity"]:.2f}' for x in cells] + [lo if lo == hi else f'{lo}--{hi}']
                            + [f'{sgn(min(ds_))} to {sgn(max(ds_))}'])
                rows.append(' & '.join(lead + body) + ' \\\\')
            rows.append('\\midrule')
    rows = rows[:-1]
    head = ['\\begin{tabular}{@{}lrcccccrc@{}}', '\\toprule',
            ' & & \\multicolumn{5}{c}{Purity of the initial pool (\\%), by tie rule} & \\multicolumn{2}{c}{Range over the five rules} \\\\',
            '\\cmidrule(lr){3-7}\\cmidrule(l){8-9}',
            ' & '.join(['$q$', hc('Tied', 'instances', align='r'),
                        hc('Smaller', 'index', '(default)'), hc('Larger', 'index'), hc('Random', '(3 draws)'),
                        hc('Smaller', 'spectral', 'angle'), 'Abstain',
                        hc('Changed', 'pairs', align='r'), hc('RF OA', 'change (pp)')]) + ' \\\\',
            '\\midrule']
    return write('ts_ties.tex', head + rows + ['\\bottomrule', '\\end{tabular}'])


JOINT_LABEL = {'default': ('Per-modality', '(default)'),
               'gate=independent,cost=joint': ('Joint reference,', 'per-modality gate'),
               'gate=joint,cost=joint': ('Joint reference,', 'joint gate')}
NORM_LABEL = {'default': 'None (default)', 'norm=median': 'Median scaling',
              'norm=zscore': '$z$-score', 'norm=percentile': 'Within-class percentile'}


def group_row(ds, rho, ncol):
    return f'\\multicolumn{{{ncol}}}{{@{{}}l}}{{\\textit{{{ds}, $\\rho={RHO_TEX[rho]}$}}}} \\\\'


def table_joint(c):
    rows = []
    for ds in DATASETS:
        for rho in RHOS:
            rows.append(group_row(ds, rho, 7))
            for j, v in enumerate(('default',) + JOINT):
                if j:
                    rows.append('\\addlinespace[2pt]')
                for k, rule in enumerate(RULES):
                    x = c[(ds, rho, v, rule)]
                    rows.append(' & '.join([
                        JOINT_LABEL[v][k], rule.capitalize(), num(x['pool']), f'{x["purity"]:.2f}',
                        '--' if x['dp'] is None else ci(x['dp']), f'{x["rf"]:.2f}',
                        '--' if x['d'] is None else ci(x['d'])]) + ' \\\\')
            rows.append('\\midrule')
    rows = rows[:-1]
    head = ['\\begin{tabular}{@{}llrcccc@{}}', '\\toprule',
            ' & & & \\multicolumn{2}{c}{Purity (\\%)} & \\multicolumn{2}{c}{RF OA (\\%)} \\\\',
            '\\cmidrule(lr){4-5}\\cmidrule(l){6-7}',
            'Reference & Rule & Pool & Mean & Change (pp) & Mean & Change (pp) \\\\',
            '\\midrule']
    return write('ts_joint.tex', head + rows + ['\\bottomrule', '\\end{tabular}'])


def table_norm(c):
    rows = []
    for ds in DATASETS:
        for rho in RHOS:
            rows.append(group_row(ds, rho, 6))
            for v in ('default',) + NORMS:
                x = c[(ds, rho, v, 'competitive')]
                rows.append(' & '.join([
                    NORM_LABEL[v], num(x['pool']), f'{x["purity"]:.2f}', '--' if x['dp'] is None else ci(x['dp']),
                    f'{x["rf"]:.2f}', '--' if x['d'] is None else ci(x['d'])]) + ' \\\\')
            rows.append('\\midrule')
    rows = rows[:-1]
    head = ['\\begin{tabular}{@{}lrcccc@{}}', '\\toprule',
            ' & & \\multicolumn{2}{c}{Purity (\\%)} & \\multicolumn{2}{c}{RF OA (\\%)} \\\\',
            '\\cmidrule(lr){3-4}\\cmidrule(l){5-6}',
            'Class-wise cost normalization & Pool & Mean & Change (pp) & Mean & Change (pp) \\\\',
            '\\midrule']
    return write('ts_norm.tex', head + rows + ['\\bottomrule', '\\end{tabular}'])


# ----------------------------------------------------------------------------- caption figures
def excludes_zero(t):
    return t[1] > 0 or t[2] < 0


def report(ties_rows, ties, joint, norm):
    contested = sum(int(r['contested_instances']) for r in ties_rows)
    exact = sum(int(r['exact_ties']) for r in ties_rows)
    print(f'R1.1 exact ties: {exact} of {contested:,} contested instances over {len(ties_rows)} scene splits')
    near = {k: v for k, v in ties.items() if k[2] != '0.0'}
    print(f'R1.1 near-tie cells: {len(near)}; RF OA CIs excluding zero: '
          f'{[k for k, v in near.items() if excludes_zero(v["d"])]}')
    dr = [v['d'][0] for v in near.values()]
    print(f'R1.1 RF OA change point estimates: {min(dr):+.2f} .. {max(dr):+.2f}')
    for rule in TIE_RULES:
        dp = [ties[k]['purity'] - ties[(k[0], k[1], '0.0', rule)]['purity'] for k in near if k[3] == rule]
        drr = [ties[k]['d'][0] for k in near if k[3] == rule]
        print(f'  {rule:14s} purity change vs submitted {min(dp):+.2f} .. {max(dp):+.2f}; RF {min(drr):+.2f} .. {max(drr):+.2f}')
    ab = [(k, ties[k]['pool'], ties[(k[0], k[1], '0.0', 'abstain')]['pool']) for k in near if k[3] == 'abstain']
    print('  abstain pool shrink (%):', ', '.join(f'{k[0]} {k[1]} q={k[2]}: {100 * (1 - a / b):.1f}' for k, a, b in ab))
    for name, cells in (('R3.4', joint), ('R3.5', norm)):
        alt = {k: v for k, v in cells.items() if k[2] != 'default'}
        print(f'{name} cells: {len(alt)}; purity CI excluding zero: {[k for k, v in alt.items() if excludes_zero(v["dp"])]}')
        print(f'{name} RF OA CI excluding zero: {[k for k, v in alt.items() if excludes_zero(v["d"])]}')
        print(f'{name} purity change {min(v["dp"][0] for v in alt.values()):+.2f} .. {max(v["dp"][0] for v in alt.values()):+.2f}; '
              f'RF change {min(v["d"][0] for v in alt.values()):+.2f} .. {max(v["d"][0] for v in alt.values()):+.2f}')


def main():
    g, ties_rows = load()
    ties = tie_cells(g)
    joint = variant_cells(g, 'joint_reference', JOINT, RULES)
    norm = variant_cells(g, 'class_norm', NORMS, ('competitive',))
    n = check_summary(ties, joint, norm)
    print(f'SUMMARY.md check passed ({n} tie rows, 16 joint rows, 12 normalisation rows, reference rows).')
    report(ties_rows, ties, joint, norm)
    for p in (table_ties(ties), table_joint(joint), table_norm(norm)):
        print('wrote', p)


if __name__ == '__main__':
    main()
