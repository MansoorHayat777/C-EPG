"""Print-size figures for the LaTeX manuscript (text width 5.5 in, ~7 pt type).

Writes vector PDFs to paper_assets/latex/figures/: fig3_split_level.pdf, fig4_decomposition.pdf,
fig5_classwise.pdf. Same data, palette and split-level inference as the screen versions.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'paper_assets' / 'latex' / 'figures'
EXP = ROOT / 'results' / 'experiments'
PAIRED = ROOT / 'paper_assets' / 'figure3_quantitative_results' / 'paired_results.csv'
CLASSWISE = ROOT / 'paper_figure_inputs' / 'classwise_accuracy.csv'

BLUE, ORANGE, SLATE = '#2a78d6', '#eb6834', '#52514e'
INK, MUTED, GRID, AXIS, CONN, SURF = '#0b0b0b', '#898781', '#e1e0d9', '#c3c2b7', '#a9a7a0', '#ffffff'
SPLITS = [42, 123, 2021, 3407, 9999]


def setup() -> None:
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 8,
        'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'axes.edgecolor': AXIS, 'text.color': INK,
        'axes.labelcolor': INK, 'xtick.color': SLATE, 'ytick.color': SLATE, 'figure.facecolor': SURF,
        'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'pdf.fonttype': 42,
    })


def style(ax, grid_axis='y') -> None:
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(length=0)


def ci(d: np.ndarray) -> tuple[float, float, float]:
    m = float(d.mean())
    h = float(t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
    return m, m - h, m + h


def paired_rows() -> list[dict]:
    rows = []
    for r in csv.DictReader(open(PAIRED, encoding='utf-8')):
        r['split'] = int(r['split'])
        for k in ('oa', 'aa', 'kappa'):
            r[k] = float(r[k]) * 100
        rows.append(r)
    return rows


def split_table(rows, ds, metric):
    out = []
    for s in sorted({r['split'] for r in rows if r['dataset'] == ds}):
        e = {'split': s}
        for m in ('PGPL', 'C-EPG'):
            e[m] = [r[metric] for r in rows if r['dataset'] == ds and r['split'] == s and r['method'] == m]
        out.append(e)
    return out


def fig3() -> None:
    rows = paired_rows()
    fig = plt.figure(figsize=(5.5, 4.35))
    gs = fig.add_gridspec(2, 2, height_ratios=(1, 0.86), hspace=0.62, wspace=0.28, top=0.9, bottom=0.11, left=0.09, right=0.985)
    for col, (ds, letter) in enumerate((('MUUFL', 'a'), ('Trento', 'b'))):
        ax = fig.add_subplot(gs[0, col])
        table = split_table(rows, ds, 'oa')
        off = 0.1
        for x, e in enumerate(table):
            pm, cm = np.mean(e['PGPL']), np.mean(e['C-EPG'])
            if len(e['PGPL']) > 1:
                ax.scatter([x - off] * len(e['PGPL']), e['PGPL'], s=6, marker='o', color=BLUE, alpha=0.35, linewidth=0, zorder=2)
                ax.scatter([x + off] * len(e['C-EPG']), e['C-EPG'], s=7, marker='^', color=ORANGE, alpha=0.35, linewidth=0, zorder=2)
            ax.plot([x - off, x + off], [pm, cm], color=CONN, linewidth=1.0, zorder=1)
            ax.scatter(x - off, pm, s=22, marker='o', color=BLUE, edgecolor=SURF, linewidth=0.6, zorder=3)
            ax.scatter(x + off, cm, s=24, marker='^', color=ORANGE, edgecolor=SURF, linewidth=0.6, zorder=3)
        d = np.array([np.mean(e['C-EPG']) - np.mean(e['PGPL']) for e in table])
        m, lo, hi = ci(d)
        note = f'$\\Delta$OA {m:+.2f}\n95% CI [{lo:+.1f}, {hi:+.1f}]\nwon {int((d > 0).sum())}/5 splits'
        ax.text(0.98, 0.03, note, transform=ax.transAxes, ha='right', va='bottom', fontsize=5.8, color=SLATE,
                bbox={'boxstyle': 'round,pad=0.3', 'fc': SURF, 'ec': AXIS, 'lw': 0.5})
        ax.set_xticks(range(5), [str(e['split']) for e in table])
        ax.set_xlim(-0.6, 4.6)
        ax.set_xlabel('Held-out split')
        if col == 0:
            ax.set_ylabel('Overall accuracy (%)')
        ax.text(0, 1.05, f'({letter}) {ds}', transform=ax.transAxes, fontsize=8, fontweight='bold')
        style(ax)
    ax = fig.add_subplot(gs[1, :])
    entries = []
    for ds in ('MUUFL', 'Trento'):
        for metric, label in (('oa', 'OA'), ('aa', 'AA'), ('kappa', '$\\kappa$')):
            tb = split_table(rows, ds, metric)
            dd = np.array([np.mean(e['C-EPG']) - np.mean(e['PGPL']) for e in tb])
            entries.append((f'{ds} {label}', *ci(dd)))
    pos = np.arange(len(entries))[::-1]
    for p, (label, m, lo, hi) in zip(pos, entries):
        ax.plot([lo, hi], [p, p], color=ORANGE, linewidth=1.2, zorder=2)
        for end in (lo, hi):
            ax.plot([end, end], [p - 0.14, p + 0.14], color=ORANGE, linewidth=1.2, zorder=2)
        ax.scatter(m, p, s=20, color=ORANGE, edgecolor=SURF, linewidth=0.6, zorder=3)
        ax.text(hi + 0.5, p, f'{m:+.2f}', va='center', fontsize=6, color=SLATE)
    ax.axvline(0, color=MUTED, linewidth=0.9, zorder=1)
    ax.axhline(2.5, color=GRID, linewidth=0.8, linestyle='--', zorder=0)
    ax.set_yticks(pos, [e[0] for e in entries])
    ax.set_xlim(-6, 23)
    ax.set_xlabel('Paired change, C-EPG $-$ PGPL (pp; bars: 95% CI over five splits)')
    ax.text(0, 1.06, '(c) Effect across metrics', transform=ax.transAxes, fontsize=8, fontweight='bold')
    style(ax, 'x')
    fig.legend(handles=[
        Line2D([0], [0], marker='o', ls='none', ms=4.5, mfc=BLUE, mec=SURF, label='PGPL (independent, $\\rho$=10%)'),
        Line2D([0], [0], marker='^', ls='none', ms=5, mfc=ORANGE, mec=SURF, label='C-EPG (competitive, $\\rho$=5%; faint: single seeds)')],
        loc='upper center', ncol=2, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 1.0))
    fig.savefig(OUT / 'fig3_split_level.pdf', bbox_inches='tight')
    plt.close(fig)


CELLS = {
    'MUUFL': {('ind', 10): 'muufl_inductive_v1_pgpl_baseline', ('ind', 5): 'muufl_inductive_v1_epg_topk_005',
              ('comp', 5): 'muufl_inductive_v1_competitive_epg_topk_005', ('comp', 10): 'muufl_inductive_v1_competitive_epg_topk_010'},
    'Trento': {('ind', 10): 'trento_inductive_v1_pgpl_baseline', ('ind', 5): 'trento_inductive_v1_epg_topk_005',
               ('comp', 5): 'trento_inductive_v1_competitive_epg', ('comp', 10): 'trento_inductive_v1_competitive_epg_topk_010'},
}


def cell_oa(ds, key):
    return np.array([json.loads((EXP / f'{CELLS[ds][key]}_split{s}' / ds / 'summary.json').read_text())['oa'] * 100 for s in SPLITS])


def fig4() -> None:
    contrasts = (('Budget\n(independent)', ('ind', 5), ('ind', 10), 'b'), ('Budget\n(competitive)', ('comp', 5), ('comp', 10), 'b'),
                 ('Competition\n($\\rho$=10%)', ('comp', 10), ('ind', 10), 'c'), ('Competition\n($\\rho$=5%)', ('comp', 5), ('ind', 5), 'c'))
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.3))
    rng = np.random.default_rng(3)
    for ax, ds, letter in zip(axes, ('MUUFL', 'Trento'), 'ab'):
        for x, (label, a, b, kind) in enumerate(contrasts):
            d = cell_oa(ds, a) - cell_oa(ds, b)
            colour, marker = (ORANGE, 'o') if kind == 'c' else (SLATE, 'D')
            ax.scatter(x + rng.uniform(-0.1, 0.1, 5), d, s=12, marker=marker, color=colour, alpha=0.55, linewidth=0, zorder=2)
            ax.plot([x - 0.25, x + 0.25], [d.mean()] * 2, color=colour, linewidth=1.8, zorder=3)
            ax.text(x + 0.3, d.mean(), f'{d.mean():+.1f}', va='center', fontsize=6, color=SLATE)
        ax.axhline(0, color=MUTED, linewidth=0.9, zorder=1)
        ax.set_xticks(range(4), [c[0] for c in contrasts], fontsize=5.8)
        ax.set_xlim(-0.6, 3.8)
        if letter == 'a':
            ax.set_ylabel('Change in OA (pp)')
        ax.text(0, 1.04, f'({letter}) {ds}', transform=ax.transAxes, fontsize=8, fontweight='bold')
        style(ax)
    fig.tight_layout()
    fig.savefig(OUT / 'fig4_decomposition.pdf', bbox_inches='tight')
    plt.close(fig)


def fig5() -> None:
    data = list(csv.DictReader(open(CLASSWISE, encoding='utf-8')))
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.4), gridspec_kw={'width_ratios': (1.5, 1)})
    for ax, ds in zip(axes, ('MUUFL', 'Trento')):
        sub = [r for r in data if r['dataset'] == ds]
        names = list(dict.fromkeys(r['class_name'] for r in sub))
        x = np.arange(len(names))
        for k, (method, colour, off) in enumerate((('PGPL', BLUE, -0.19), ('C-EPG', ORANGE, 0.19))):
            vals = [float([r for r in sub if r['class_name'] == n and r['method'] == method][0]['accuracy']) * 100 for n in names]
            ax.bar(x + off, vals, 0.36, color=colour, label=method, linewidth=0)
        ax.set_xticks(x, names, rotation=40, ha='right', fontsize=5.6)
        ax.set_ylim(0, 100)
        ax.text(0, 1.04, ds, transform=ax.transAxes, fontsize=8, fontweight='bold')
        style(ax)
    axes[0].set_ylabel('Class accuracy (%)')
    axes[0].legend(frameon=False, fontsize=6.5, loc='upper right', ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / 'fig5_classwise.pdf', bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    setup()
    fig3(); fig4(); fig5()
    print('wrote', *sorted(p.name for p in OUT.iterdir()))
