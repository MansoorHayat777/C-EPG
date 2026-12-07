"""Supplementary figure: initial-pool purity gain versus test OA gain (reviewer comment on correlation).

Input:  electronics_revision/results/purity_oa_pairs.csv (written by purity_oa_correlation.py; one row per
        admission rule x dataset x rho x split, gains relative to independent selection on the same split and rho).
Check:  electronics_revision/results/purity_oa_correlation.json (the recomputed statistics must match it).
Output: electronics_revision/manuscript/Electronics_Overleaf/supplement/figures/figS_purity_oa.pdf

Statistics are recomputed here from the pairs: Pearson r with a Fisher-z 95% CI (r +/- 1.96/sqrt(n-3) on the
z scale, as in purity_oa_correlation.py), Spearman rank correlation, and an ordinary least-squares line.
Read-only with respect to every other file.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]  # electronics_revision/
PAIRS = ROOT / 'results' / 'purity_oa_pairs.csv'
SUMMARY = ROOT / 'results' / 'purity_oa_correlation.json'
OUT = ROOT / 'manuscript' / 'Electronics_Overleaf' / 'supplement' / 'figures' / 'figS_purity_oa.pdf'

# House style (generate_latex_figures.py)
BLUE, ORANGE, SLATE = '#2a78d6', '#eb6834', '#52514e'
INK, GRID, AXIS, CONN, SURF = '#0b0b0b', '#e1e0d9', '#c3c2b7', '#a9a7a0', '#ffffff'
BROWN = '#9a3a10'  # darker orange-brown for Trento in panel (a); vs ORANGE: normal-vision dE 19.7, CVD dE 17.9

# Panel (b): every rule code in the CSV mapped to the manuscript's name, a color and a marker.
# Palette validated all-pairs (light surface): worst CVD dE 8.3, worst normal-vision dE 17.4; markers differ too.
RULES = {
    'pre_admission_competitive': ('Competitive\nassignment', ORANGE, '^'),
    'post_admission_min_score': ('Post-admission\ndeduplication', '#6a4ce2', 's'),
    'quota_preserving_competitive': ('Quota-preserving\ncompetitive', '#00a888', 'D'),
    'count_matched_score': ('Count-matched\ncontrol', '#0b6e69', 'v'),
    'conflict_removal_only': ('Strict removal', '#c2185b', 'X'),
}
DATASETS = {'MUUFL': (ORANGE, '^'), 'Trento': (BROWN, 's')}


def setup() -> None:
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 8,
        'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'axes.edgecolor': AXIS, 'text.color': INK,
        'axes.labelcolor': INK, 'xtick.color': SLATE, 'ytick.color': SLATE, 'figure.facecolor': SURF,
        'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'pdf.fonttype': 42, 'mathtext.fontset': 'dejavusans',
    })


def style(ax) -> None:
    ax.grid(axis='y', color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(length=0)
    ax.axhline(0, color=CONN, linewidth=0.5, zorder=1)
    ax.axvline(0, color=CONN, linewidth=0.5, zorder=1)


def correlation(x: np.ndarray, y: np.ndarray) -> dict:
    n = len(x)
    r, p = stats.pearsonr(x, y)
    rs, ps = stats.spearmanr(x, y)
    z, se = math.atanh(r), 1 / math.sqrt(n - 3)
    lo, hi = math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se)
    slope, intercept = np.polyfit(x, y, 1)
    return {'n': n, 'pearson_r': float(r), 'pearson_ci95': [lo, hi], 'pearson_p': float(p),
            'spearman_rho': float(rs), 'spearman_p': float(ps), 'slope': float(slope), 'intercept': float(intercept)}


def check(name: str, mine: dict, ref: dict) -> None:
    for k_mine, k_ref in (('n', 'n'), ('pearson_r', 'pearson_r'), ('spearman_rho', 'spearman_rho'),
                          ('slope', 'slope_pp_OA_per_pp_purity')):
        assert abs(mine[k_mine] - ref[k_ref]) < 1e-9, (name, k_mine, mine[k_mine], ref[k_ref])
    for a, b in zip(mine['pearson_ci95'], ref['pearson_ci95']):
        assert abs(a - b) < 1e-9, (name, 'ci', mine['pearson_ci95'], ref['pearson_ci95'])


def report(name: str, s: dict) -> None:
    print(f"{name:32s} n={s['n']:3d}  Pearson r={s['pearson_r']:+.4f}  95% CI [{s['pearson_ci95'][0]:+.4f}, "
          f"{s['pearson_ci95'][1]:+.4f}]  p={s['pearson_p']:.2e}  Spearman={s['spearman_rho']:+.4f}  "
          f"p={s['spearman_p']:.2e}  OLS: dOA = {s['intercept']:+.3f} + {s['slope']:.3f} x dPurity")


def annotation(s: dict, spearman: bool = True) -> str:
    lo, hi = s['pearson_ci95']
    text = f"Pearson $r$ = {s['pearson_r']:+.2f} [{lo:.2f}, {hi:.2f}]\n"
    if spearman:
        text += f"Spearman $r_\\mathrm{{s}}$ = {s['spearman_rho']:+.2f}, "
    return text + f"$n$ = {s['n']}"


def fit_line(ax, x: np.ndarray, s: dict) -> None:
    xs = np.array([x.min(), x.max()])
    ax.plot(xs, s['intercept'] + s['slope'] * xs, color=SLATE, linewidth=1.0, zorder=2, solid_capstyle='round')


def note(ax, text: str, x: float, y: float, ha: str, va: str) -> None:
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=5.8, color=INK, linespacing=1.35,
            bbox={'boxstyle': 'round,pad=0.3', 'fc': SURF, 'ec': AXIS, 'lw': 0.5}, zorder=5)


def main() -> None:
    df = pd.read_csv(PAIRS)
    unknown = set(df['rule']) - set(RULES)
    assert not unknown, f'unmapped rule codes: {unknown}'
    assert len(df) == 100 and df.groupby('rule').size().eq(20).all()

    comp = df[df['rule'] == 'pre_admission_competitive']
    s_a = correlation(comp['d_purity'].to_numpy(), comp['d_OA'].to_numpy())
    s_b = correlation(df['d_purity'].to_numpy(), df['d_OA'].to_numpy())
    ref = json.loads(SUMMARY.read_text(encoding='utf-8'))
    check('competitive', s_a, ref['competitive_only_both_datasets'])
    check('all rules', s_b, ref['all_rules_all_cells'])
    # scipy's own Fisher-z interval (exact normal quantile) as a second check on the CI
    ci_a = stats.pearsonr(comp['d_purity'], comp['d_OA']).confidence_interval(0.95)
    ci_b = stats.pearsonr(df['d_purity'], df['d_OA']).confidence_interval(0.95)

    print('Recomputed from', PAIRS.relative_to(ROOT.parent))
    report('(a) competitive vs independent', s_a)
    print(f"{'':32s} scipy Fisher-z CI [{ci_a.low:+.4f}, {ci_a.high:+.4f}]")
    report('(b) all five rules vs indep.', s_b)
    print(f"{'':32s} scipy Fisher-z CI [{ci_b.low:+.4f}, {ci_b.high:+.4f}]")
    for ds in DATASETS:
        sub = comp[comp['dataset'] == ds]
        report(f'    competitive, {ds}', correlation(sub['d_purity'].to_numpy(), sub['d_OA'].to_numpy()))
    print('    sign agreement (competitive):', f"{np.mean(np.sign(comp['d_purity']) == np.sign(comp['d_OA'])):.2f}")
    print('All values match', SUMMARY.relative_to(ROOT.parent), 'to 1e-9.')

    setup()
    fig = plt.figure(figsize=(5.5, 2.6))
    gs = fig.add_gridspec(1, 2, left=0.075, right=0.795, bottom=0.155, top=0.895, wspace=0.34)

    # (a) competitive assignment vs independent selection
    ax = fig.add_subplot(gs[0, 0])
    style(ax)
    fit_line(ax, comp['d_purity'].to_numpy(), s_a)
    for ds, (color, marker) in DATASETS.items():
        for rho, filled in ((0.05, True), (0.10, False)):
            d = comp[(comp['dataset'] == ds) & np.isclose(comp['rho'], rho)]
            ax.scatter(d['d_purity'], d['d_OA'], s=16, marker=marker, zorder=3 if filled else 4,
                       facecolor=color if filled else SURF, edgecolor=color, linewidth=0.8)
    ax.set_xlim(-3.5, 11.5)
    ax.set_xticks(range(-2, 11, 2))
    ax.set_ylim(-5, 26)
    ax.set_xlabel('Initial-pool purity gain (pp)')
    ax.set_ylabel('OA gain (pp)')
    ax.text(0, 1.05, '(a) Competitive vs independent', transform=ax.transAxes, fontsize=8, fontweight='bold')
    note(ax, annotation(s_a), 0.03, 0.97, 'left', 'top')
    handles = [Line2D([], [], linestyle='none', marker='^', markersize=4.2, markerfacecolor=ORANGE,
                      markeredgecolor=ORANGE, markeredgewidth=0.8, label='MUUFL'),
               Line2D([], [], linestyle='none', marker='s', markersize=3.8, markerfacecolor=BROWN,
                      markeredgecolor=BROWN, markeredgewidth=0.8, label='Trento'),
               Line2D([], [], linestyle='none', marker='o', markersize=3.8, markerfacecolor=SLATE,
                      markeredgecolor=SLATE, markeredgewidth=0.8, label=r'$\rho$ = 5% (filled)'),
               Line2D([], [], linestyle='none', marker='o', markersize=3.8, markerfacecolor=SURF,
                      markeredgecolor=SLATE, markeredgewidth=0.8, label=r'$\rho$ = 10% (open)'),
               Line2D([], [], color=SLATE, linewidth=1.0, label='Least-squares fit')]
    ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.01, 0.80), ncol=1, fontsize=5.8,
              frameon=False, handlelength=1.3, handletextpad=0.4, labelspacing=0.35, borderaxespad=0.2)

    # (b) all five admission rules vs independent selection
    ax = fig.add_subplot(gs[0, 1])
    style(ax)
    fit_line(ax, df['d_purity'].to_numpy(), s_b)
    for code, (label, color, marker) in RULES.items():
        d = df[df['rule'] == code]
        ax.scatter(d['d_purity'], d['d_OA'], s=16 if marker != 'X' else 20, marker=marker, facecolor=color,
                   edgecolor=SURF, linewidth=0.4, alpha=0.9, zorder=3, label=label)
    ax.set_xlim(-9.5, 28.5)
    ax.set_ylim(-24, 29)
    ax.set_xlabel('Initial-pool purity gain (pp)')
    ax.set_ylabel('OA gain (pp)')
    ax.text(0, 1.05, '(b) Five rules vs independent', transform=ax.transAxes, fontsize=8, fontweight='bold')
    note(ax, annotation(s_b), 0.03, 0.97, 'left', 'top')
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color=SLATE, linewidth=1.0))
    labels.append('Least-squares\nfit')
    ax.legend(handles, labels, loc='center left', bbox_to_anchor=(1.03, 0.5), fontsize=5.8, frameon=False,
              handlelength=1.3, handletextpad=0.4, labelspacing=0.75, borderaxespad=0.0,
              title='Admission rule', title_fontsize=6.2, alignment='left')

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    plt.close(fig)
    print('Wrote', OUT)


if __name__ == '__main__':
    main()
