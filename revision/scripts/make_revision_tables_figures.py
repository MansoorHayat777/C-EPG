"""Tables and figure for the MDPI Electronics revision from the G1/G2 GPU runs.

Reads electronics_revision/results/gpu/analysis/*.csv (written by analyze_gpu_runs.py) and writes
  manuscript/Electronics_Overleaf/tables/tpoolclass.tex   class-wise pool before/after self-training (G1)
  manuscript/Electronics_Overleaf/tables/tlambda.tex      modality-weight sweep, full pipeline (G2 + G1 seed 2026)
  manuscript/Electronics_Overleaf/figures/fig_pool_rounds.pdf   focus classes over expansion rounds (G1)
and prints every number quoted in the manuscript text.

Usage: python electronics_revision/scripts/make_revision_tables_figures.py [--preview out.png]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import stats

REV = Path(__file__).resolve().parents[1]
A = REV / 'results' / 'gpu' / 'analysis'
MS = REV / 'manuscript' / 'Electronics_Overleaf'
I, C = 'independent', 'pre_admission_competitive'

# Palette and type of the existing manuscript figures (generate_latex_figures.py).
BLUE, ORANGE, SLATE = '#2a78d6', '#eb6834', '#52514e'
INK, GRID, AXIS, SURF = '#0b0b0b', '#e1e0d9', '#c3c2b7', '#ffffff'


def arrow(a, b, fmt):
    return f'{fmt(a)}$\\rightarrow${fmt(b)}'


def tci(d):
    d = np.asarray(d, float)
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), d.mean() - h, d.mean() + h


def sgn(x, nd=2):
    s = f'{abs(x):.{nd}f}'
    return f'$+${s}' if x >= 0 else f'$-${s}'


def load_pool():
    p = pd.read_csv(A / 'g1_pool_dynamics.csv')
    p['correct'] = p.n_pseudo * p.purity_pseudo.fillna(0) / 100.0
    return p


def class_table(p, names):
    g1 = p[p.group == 'g1']
    init = g1[g1.event == 'init']
    end = g1[g1.event == 'final']
    con = pd.read_csv(A / 'g1_contested_pixels.csv')
    rows, out = [], {}
    for ds in ['MUUFL', 'Trento']:
        nrun = {m: g1[(g1.dataset == ds) & (g1.method == m)].tag.nunique() for m in (I, C)}
        for cls in sorted(g1[g1.dataset == ds].cls.unique()) + ['all']:
            r = {}
            for stage, d in (('init', init), ('end', end)):
                for m in (I, C):
                    x = d[(d.dataset == ds) & (d.method == m)]
                    if cls != 'all':
                        x = x[x.cls == cls]
                    r[(stage, 'n', m)] = x.n_pseudo.sum() / nrun[m]
                    # Purity as everywhere in the manuscript: mean over runs of the per-run purity
                    # (runs in which the class holds no pseudo-label are skipped).
                    per_run = x.groupby('tag').agg(n=('n_pseudo', 'sum'), c=('correct', 'sum'))
                    per_run = per_run[per_run.n > 0]
                    r[(stage, 'pur', m)] = float((100 * per_run.c / per_run.n).mean()) if len(per_run) else np.nan
                    y = con[(con.dataset == ds) & (con.method == m)]
                    if cls != 'all':
                        y = y[y.cls == cls]
                    col = 'init_n' if stage == 'init' else 'final_n'
                    r[(stage, 'con', m)] = y[col].sum() / nrun[m]
            out[(ds, cls)] = r
            name = 'All classes' if cls == 'all' else names[(ds, cls)]
            f0 = lambda v: f'{v:,.0f}'.replace(',', '{,}')
            f1 = lambda v: '--' if np.isnan(v) else f'{v:.1f}'
            if cls == 'all':
                rows.append('\\cmidrule(lr){2-8}')
            rows.append(' & '.join([ds if cls == 1 else '', name,
                                    arrow(r[('init', 'n', I)], r[('init', 'n', C)], f0),
                                    arrow(r[('end', 'n', I)], r[('end', 'n', C)], f0),
                                    arrow(r[('init', 'pur', I)], r[('init', 'pur', C)], f1),
                                    arrow(r[('end', 'pur', I)], r[('end', 'pur', C)], f1),
                                    arrow(r[('init', 'con', I)], r[('init', 'con', C)], f0),
                                    arrow(r[('end', 'con', I)], r[('end', 'con', C)], f0)]) + ' \\\\')
        rows.append('\\midrule')
    rows = rows[:-1]
    tex = ['\\begin{tabular}{llcccccc}', '\\toprule',
           ' & & \\multicolumn{2}{c}{Pseudo-labels per run} & \\multicolumn{2}{c}{Purity (\\%)} & \\multicolumn{2}{c}{Contested per run} \\\\',
           '\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}',
           'Dataset & Class & Initial & End & Initial & End & Initial & End \\\\', '\\midrule'] + rows + ['\\bottomrule', '\\end{tabular}']
    (MS / 'tables' / 'tpoolclass.tex').write_text('\n'.join(tex) + '\n', encoding='utf-8')
    return out


def pool_purity_by_state(p):
    pool = p.groupby(['group', 'dataset', 'method', 'tag', 'split', 'seed', 'lam', 'snapshot', 'event']).agg(
        n=('n_pseudo', 'sum'), c=('correct', 'sum')).reset_index()
    pool['pur'] = 100 * pool.c / pool.n
    return pool


def lambda_table(pool):
    oa = pd.read_csv(A / 'g2_lambda.csv')
    fin = pool[(pool.event == 'final') & (pool.seed == 2026)]
    rows, out = [], {}
    for ds in ['MUUFL', 'Trento']:
        for lam in sorted(oa.lam.unique()):
            x = oa[(oa.dataset == ds) & (oa.lam == lam)].pivot_table(index='split', columns='method', values=['OA', 'init_purity'])
            f = fin[(fin.dataset == ds) & (fin.lam == lam)].pivot_table(index='split', columns='method', values='pur')
            d = x['OA'][C] - x['OA'][I]
            m, lo, hi = tci(d)
            r = dict(pi_I=x['init_purity'][I].mean(), pi_C=x['init_purity'][C].mean(), pe_I=f[I].mean(), pe_C=f[C].mean(),
                     oa_I=x['OA'][I].mean(), oa_C=x['OA'][C].mean(), d=m, lo=lo, hi=hi, won=int((d > 0).sum()), n=len(d),
                     pe_won=int((f[C] > f[I]).sum()))
            out[(ds, lam)] = r
            lam_s = f'{lam:g}' + (' (default)' if lam == 0.04 else '')
            rows.append(' & '.join([ds if lam == min(oa.lam) else '', lam_s,
                                    arrow(r['pi_I'], r['pi_C'], lambda v: f'{v:.1f}'),
                                    arrow(r['pe_I'], r['pe_C'], lambda v: f'{v:.1f}'),
                                    arrow(r['oa_I'], r['oa_C'], lambda v: f'{v:.2f}'),
                                    f'{sgn(m)} [{sgn(lo)}, {sgn(hi)}] {r["won"]}/{r["n"]}']) + ' \\\\')
        rows.append('\\midrule')
    rows = rows[:-1]
    tex = ['\\begin{tabular}{llcccc}', '\\toprule',
           'Dataset & $\\lambda$ & Purity, initial (\\%) & Purity, end (\\%) & OA (\\%) & OA, comp.\\ $-$ ind.\\ (pp) \\\\', '\\midrule'] + rows + [
           '\\bottomrule', '\\end{tabular}']
    (MS / 'tables' / 'tlambda.tex').write_text('\n'.join(tex) + '\n', encoding='utf-8')
    return out


FOCUS = [('MUUFL', 6, '(a) MUUFL: Water'), ('MUUFL', 9, '(b) MUUFL: Sidewalk'),
         ('Trento', 1, '(c) Trento: Apple trees'), ('Trento', 5, '(d) Trento: Vineyard')]


def rounds(p):
    """Per run, the pool after the last update of each round (round 0 = initial pool)."""
    g1 = p[p.group == 'g1']
    last = g1.groupby(['tag', 'round']).snapshot.transform('max')
    g = g1[g1.snapshot == last]
    agg = g.groupby(['dataset', 'method', 'cls', 'round']).agg(n=('n_pseudo', 'mean'), c=('correct', 'mean')).reset_index()
    agg['w'] = agg.n - agg.c
    return agg


def figure(agg, preview):
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 8,
        'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'axes.edgecolor': AXIS, 'text.color': INK,
        'axes.labelcolor': INK, 'xtick.color': SLATE, 'ytick.color': SLATE, 'figure.facecolor': SURF,
        'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'pdf.fonttype': 42,
    })
    fig, axes = plt.subplots(2, 2, figsize=(5.5, 3.9))
    for ax, (ds, cls, title) in zip(axes.flat, FOCUS):
        for m, col, mk in ((I, BLUE, 'o'), (C, ORANGE, '^')):
            d = agg[(agg.dataset == ds) & (agg.method == m) & (agg.cls == cls)].sort_values('round')
            ax.plot(d['round'], d.c, color=col, linewidth=1.4, marker=mk, markersize=2.8, markeredgewidth=0, zorder=3)
            ax.plot(d['round'], d.w, color=col, linewidth=1.2, linestyle=(0, (3, 1.6)), marker=mk, markersize=2.8,
                    markerfacecolor=SURF, markeredgecolor=col, markeredgewidth=0.7, zorder=3)
        ax.grid(axis='y', color=GRID, linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(length=0)
        ax.set_xlim(-0.4, 13.4)
        ax.set_xticks([0, 2, 4, 6, 8, 10, 12])
        ax.set_ylim(bottom=0)
        ax.text(0, 1.05, title, transform=ax.transAxes, fontsize=8, fontweight='bold')
    for ax in axes[1]:
        ax.set_xlabel('Expansion round (0 = initial pool)')
    for ax in axes[:, 0]:
        ax.set_ylabel('Pseudo-labels per run')
    handles = [Line2D([], [], color=BLUE, linewidth=1.4, marker='o', markersize=3, markeredgewidth=0, label='Independent, correct'),
               Line2D([], [], color=BLUE, linewidth=1.2, linestyle=(0, (3, 1.6)), marker='o', markersize=3, markerfacecolor=SURF,
                      markeredgecolor=BLUE, markeredgewidth=0.7, label='Independent, wrong'),
               Line2D([], [], color=ORANGE, linewidth=1.4, marker='^', markersize=3, markeredgewidth=0, label='Competitive, correct'),
               Line2D([], [], color=ORANGE, linewidth=1.2, linestyle=(0, (3, 1.6)), marker='^', markersize=3, markerfacecolor=SURF,
                      markeredgecolor=ORANGE, markeredgewidth=0.7, label='Competitive, wrong')]
    fig.legend(handles=handles, loc='upper center', ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=1.6, w_pad=1.6)
    out = MS / 'figures' / 'fig_pool_rounds.pdf'
    fig.savefig(out, bbox_inches='tight')
    if preview:
        fig.savefig(preview, dpi=200, bbox_inches='tight')
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preview', default=None)
    args = ap.parse_args()
    p = load_pool()
    cs = pd.read_csv(A / 'g1_classwise_summary.csv')
    names = {(r.dataset, r.cls): r['name'] for _, r in cs.iterrows()}

    ct = class_table(p, names)
    print('== Class table (means per run, ind -> comp)')
    for (ds, cls), r in ct.items():
        nm = 'ALL' if cls == 'all' else names[(ds, cls)]
        print(f"{ds:6s} {nm:22s} n {r[('init','n',I)]:7.1f}->{r[('init','n',C)]:7.1f} | end {r[('end','n',I)]:7.1f}->{r[('end','n',C)]:7.1f} | "
              f"pur {r[('init','pur',I)]:5.1f}->{r[('init','pur',C)]:5.1f} | end {r[('end','pur',I)]:5.1f}->{r[('end','pur',C)]:5.1f} | "
              f"con {r[('init','con',I)]:6.1f}->{r[('init','con',C)]:6.1f} | end {r[('end','con',I)]:6.1f}->{r[('end','con',C)]:6.1f}")
    for ds in ['MUUFL', 'Trento']:
        for st in ('init', 'end'):
            for m in (I, C):
                ns = [ct[(ds, c)][(st, 'n', m)] for c in sorted({k[1] for k in ct if k[0] == ds and k[1] != 'all'})]
                print(f'{ds} {st} {m}: max/min class count (of per-run means) {max(ns) / min(ns):.1f}')

    pool = pool_purity_by_state(p)
    g1 = pool[pool.group == 'g1']
    print('\n== Pool purity, every recorded state (G1)')
    for ds, d in g1.groupby('dataset'):
        piv = d.pivot_table(index=['split', 'seed', 'snapshot'], columns='method', values='pur')
        diff = piv[C] - piv[I]
        per_state = diff.groupby(level=2).mean()
        print(f'{ds}: mean diff per state {per_state.min():.2f}..{per_state.max():.2f}; states {d.snapshot.nunique()}; '
              f'run-states with comp > ind {(diff > 0).sum()}/{len(diff)}')
    print('\n== Empty classes / smallest class over all recorded states (G1 and G2)')
    for (grp, ds, m), d in p.groupby(['group', 'dataset', 'method']):
        mn = d.groupby(['tag', 'snapshot']).n_pseudo.min()
        print(f'{grp} {ds} {m}: runs {d.tag.nunique()}, states {len(mn)}, with an empty class {(mn == 0).sum()}, smallest class {mn.min()}')

    lt = lambda_table(pool)
    print('\n== Lambda table')
    for (ds, lam), r in lt.items():
        print(f"{ds} {lam:g}: init pur {r['pi_I']:.1f}->{r['pi_C']:.1f} ({r['pi_C']-r['pi_I']:+.1f}); end pur {r['pe_I']:.1f}->{r['pe_C']:.1f} "
              f"({r['pe_C']-r['pe_I']:+.1f}, comp purer on {r['pe_won']}/5); OA {r['oa_I']:.2f}->{r['oa_C']:.2f} d {r['d']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] won {r['won']}/{r['n']}")

    agg = rounds(p)
    print('\n== Focus classes: correct / wrong per run at round 0 and 13, and added between')
    for ds, cls, title in FOCUS:
        for m in (I, C):
            d = agg[(agg.dataset == ds) & (agg.method == m) & (agg.cls == cls)].set_index('round')
            print(f"{title:26s} {m[:5]}: n {d.n[0]:.0f}->{d.n[13]:.0f}; correct {d.c[0]:.0f}->{d.c[13]:.0f}; wrong {d.w[0]:.0f}->{d.w[13]:.0f}")
    out = figure(agg, args.preview)
    print('\nwrote', MS / 'tables' / 'tpoolclass.tex', MS / 'tables' / 'tlambda.tex', out)


if __name__ == '__main__':
    main()
