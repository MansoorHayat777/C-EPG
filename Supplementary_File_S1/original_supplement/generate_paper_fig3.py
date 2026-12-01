"""Generate data-faithful Figure 3 assets from completed experiment summaries."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'paper_assets' / 'figure3_quantitative_results'
MUUFL_SPLITS = (31415, 27182, 16180, 57721, 86753)
TRENTO_SPLITS = (42, 123, 2021, 3407, 9999)
COLORS = {'PGPL': '#4A5568', 'C-EPG': '#0B8F6A'}


def summary(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError('Missing completed summary: ' + str(path))
    data = json.loads(path.read_text(encoding='utf-8'))
    return {key: float(data[key]) for key in ('oa', 'aa', 'kappa')}


def mean_ci(values: np.ndarray) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    if len(values) < 2:
        return mean, 0.0
    half = float(t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))
    return mean, half


def collect() -> list[dict]:
    rows = []
    configs = (
        (2026, 'confirmation_pgpl_baseline', 'confirmation_competitive_epg'),
        (1337, 'confirmation_pgpl_seed1337', 'confirmation_competitive_epg_seed1337'),
        (3407, 'confirmation_pgpl_seed3407', 'confirmation_competitive_epg_seed3407'),
    )
    for model_seed, baseline, cepg in configs:
        for split in MUUFL_SPLITS:
            for method, name in (('PGPL', baseline), ('C-EPG', cepg)):
                values = summary(ROOT / 'results' / 'experiments' / ('muufl_inductive_v1_' + name + '_split' + str(split)) / 'MUUFL' / 'summary.json')
                rows.append({'dataset': 'MUUFL', 'model_seed': model_seed, 'split': split, 'method': method, **values})
    for split in TRENTO_SPLITS:
        for method, name in (('PGPL', 'pgpl_baseline'), ('C-EPG', 'competitive_epg')):
            values = summary(ROOT / 'results' / 'experiments' / ('trento_inductive_v1_' + name + '_split' + str(split)) / 'Trento' / 'summary.json')
            rows.append({'dataset': 'Trento', 'model_seed': 2026, 'split': split, 'method': method, **values})
    return rows


def pairs(rows: list[dict], dataset: str) -> list[dict]:
    grouped = {}
    for row in rows:
        if row['dataset'] == dataset:
            grouped.setdefault((row['model_seed'], row['split']), {})[row['method']] = row
    result = []
    for (seed, split), pair in sorted(grouped.items()):
        if set(pair) != {'PGPL', 'C-EPG'}:
            raise ValueError('Incomplete pair for ' + dataset + ', split ' + str(split))
        result.append({'model_seed': seed, 'split': split, **pair})
    return result


def setup() -> None:
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': '#13233B',
                         'axes.labelcolor': '#13233B', 'xtick.color': '#13233B', 'ytick.color': '#13233B'})


def save(fig, filename: str) -> None:
    fig.savefig(OUT / (filename + '.png'), dpi=400, bbox_inches='tight', facecolor='white')
    fig.savefig(OUT / (filename + '.pdf'), bbox_inches='tight', facecolor='white')
    plt.close(fig)


def plot_paired(data: list[dict], dataset: str, grouped: bool) -> None:
    fig, ax = plt.subplots(figsize=(12, 4.4))
    for x, row in enumerate(data):
        baseline, method = row['PGPL']['oa'] * 100, row['C-EPG']['oa'] * 100
        line_color = COLORS['C-EPG'] if method >= baseline else '#D35D4A'
        ax.plot([x, x], [baseline, method], color=line_color, linewidth=1.8, zorder=1)
        ax.scatter(x, baseline, s=46, color=COLORS['PGPL'], edgecolor='white', linewidth=0.8, zorder=2)
        ax.scatter(x, method, s=46, color=COLORS['C-EPG'], edgecolor='white', linewidth=0.8, zorder=2)
    if grouped:
        for boundary in (4.5, 9.5):
            ax.axvline(boundary, color='#C9D2DC', linewidth=1, linestyle='--')
        for x, seed in zip((2, 7, 12), (2026, 1337, 3407)):
            ax.text(x, 1.02, 'Model seed ' + str(seed), transform=ax.get_xaxis_transform(), ha='center', va='bottom')
    deltas = np.array([item['C-EPG']['oa'] - item['PGPL']['oa'] for item in data]) * 100
    mean, half = mean_ci(deltas)
    note = 'n = {} matched runs\nmean delta OA = {:+.2f} pp\n95% CI [{:+.2f}, {:+.2f}]\nwins = {}/{}'.format(
        len(data), mean, mean-half, mean+half, int((deltas > 0).sum()), len(data))
    ax.text(0.985, 0.035, note, transform=ax.transAxes, ha='right', va='bottom', fontsize=9,
            bbox={'boxstyle': 'round,pad=0.45', 'facecolor': '#F4F7FA', 'edgecolor': '#B9C6D3'})
    ax.set_ylabel('Overall accuracy (%)')
    ax.set_xlabel('Matched data split')
    ax.set_xticks(np.arange(len(data)), [str(item['split']) for item in data])
    ax.grid(axis='y', color='#E2E8F0', linewidth=0.8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.scatter([], [], color=COLORS['PGPL'], label='PGPL')
    ax.scatter([], [], color=COLORS['C-EPG'], label='C-EPG')
    ax.legend(frameon=False, loc='upper left', ncol=2)
    letter = 'a' if dataset == 'MUUFL' else 'b'
    save(fig, 'fig3_' + letter + '_' + dataset.lower() + '_paired_oa')


def plot_summary(rows: list[dict]) -> None:
    datasets = ('MUUFL', 'Trento')
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.7), gridspec_kw={'width_ratios': (1, 1.35)})
    ax = axes[0]
    for y, dataset in enumerate(datasets):
        deltas = np.array([item['C-EPG']['oa'] - item['PGPL']['oa'] for item in pairs(rows, dataset)]) * 100
        mean, half = mean_ci(deltas)
        ax.errorbar(mean, y, xerr=half, fmt='o', color=COLORS['C-EPG'], ecolor=COLORS['C-EPG'], capsize=5, markersize=8)
        ax.text(mean + half + 0.3, y, '{:+.2f} pp'.format(mean), va='center')
    ax.axvline(0, color=COLORS['PGPL'], linewidth=1)
    ax.set_yticks(range(len(datasets)), datasets)
    ax.invert_yaxis()
    ax.set_xlabel('Paired OA change, C-EPG minus PGPL (percentage points)')
    ax.grid(axis='x', color='#E2E8F0', linewidth=0.8)
    ax.spines[['top', 'right']].set_visible(False)

    ax = axes[1]
    metrics, labels = ('oa', 'aa', 'kappa'), ('OA', 'AA', 'Kappa')
    x, width = np.arange(3), 0.17
    for metric_index, metric in enumerate(metrics):
        for ds_index, dataset in enumerate(datasets):
            for method_index, method in enumerate(('PGPL', 'C-EPG')):
                values = np.array([row[metric] for row in rows if row['dataset'] == dataset and row['method'] == method])
                mean, half = mean_ci(values)
                offset = (ds_index - 0.5) * 0.42 + (method_index - 0.5) * width
                label = dataset + ' ' + method if metric_index == 0 else None
                ax.errorbar(metric_index + offset, mean, yerr=half, fmt='o', color=COLORS[method], capsize=3,
                            markersize=6, label=label)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('Metric value')
    ax.grid(axis='y', color='#E2E8F0', linewidth=0.8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc='lower right')
    save(fig, 'fig3_c_effect_and_metric_summary')


def draw_paired_axis(ax, data: list[dict], dataset: str, grouped: bool, letter: str) -> None:
    """Draw a spacious paired comparison panel for the final manuscript figure."""
    for x, row in enumerate(data):
        baseline, method = row['PGPL']['oa'] * 100, row['C-EPG']['oa'] * 100
        line_color = COLORS['C-EPG'] if method >= baseline else '#D35D4A'
        ax.plot([x - 0.12, x + 0.12], [baseline, method], color=line_color, linewidth=2.0, zorder=1)
        ax.scatter(x - 0.12, baseline, s=58, marker='o', color=COLORS['PGPL'], edgecolor='white', linewidth=0.9, zorder=3)
        ax.scatter(x + 0.12, method, s=58, marker='o', color=COLORS['C-EPG'], edgecolor='white', linewidth=0.9, zorder=3)
    if grouped:
        for boundary in (4.5, 9.5):
            ax.axvline(boundary, color='#C9D2DC', linewidth=1, linestyle='--')
        for x, seed in zip((2, 7, 12), (2026, 1337, 3407)):
            ax.text(x, 1.035, 'Model seed ' + str(seed), transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=10)
    deltas = np.array([item['C-EPG']['oa'] - item['PGPL']['oa'] for item in data]) * 100
    mean, half = mean_ci(deltas)
    annotation = 'Mean paired change: {:+.2f} pp\n95% CI: [{:+.2f}, {:+.2f}]\nWins: {}/{}'.format(
        mean, mean-half, mean+half, int((deltas > 0).sum()), len(data))
    ax.text(0.985, 0.06, annotation, transform=ax.transAxes, ha='right', va='bottom', fontsize=10,
            bbox={'boxstyle': 'round,pad=0.5', 'facecolor': 'white', 'edgecolor': '#B9C6D3'})
    ax.text(-0.065, 1.02, '(' + letter + ')', transform=ax.transAxes, fontsize=15, fontweight='bold')
    ax.text(0.0, 1.02, dataset, transform=ax.transAxes, fontsize=14, fontweight='bold', color='#13233B')
    ax.set_ylabel('Overall accuracy (%)')
    ax.set_xticks(np.arange(len(data)), [str(item['split']) for item in data])
    ax.grid(axis='y', color='#E2E8F0', linewidth=0.8)
    ax.spines[['top', 'right']].set_visible(False)


def plot_final_paired_figure(rows: list[dict]) -> None:
    """The manuscript-ready Figure 3: one coherent visual claim, no squeezed collage."""
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 10.5), constrained_layout=True)
    muufl_data = pairs(rows, 'MUUFL')
    trento_data = pairs(rows, 'Trento')
    draw_paired_axis(axes[0], muufl_data, 'MUUFL', grouped=True, letter='a')
    draw_paired_axis(axes[1], trento_data, 'Trento', grouped=False, letter='b')
    axes[1].set_xlabel('Fixed data split')
    axes[0].scatter([], [], marker='o', color=COLORS['PGPL'], label='PGPL')
    axes[0].scatter([], [], marker='o', color=COLORS['C-EPG'], label='C-EPG')
    axes[0].legend(frameon=False, loc='upper left', ncol=2)
    save(fig, 'fig3_paired_robustness')


def draw_paired_distribution(ax, data: list[dict], dataset: str, letter: str) -> None:
    """Show every matched OA pair without splitting the evidence across figures."""
    pgpl = np.asarray([item['PGPL']['oa'] for item in data]) * 100
    cepg = np.asarray([item['C-EPG']['oa'] for item in data]) * 100
    for index, (base, proposed) in enumerate(zip(pgpl, cepg)):
        colour = '#0B8F6A' if proposed >= base else '#D35D4A'
        jitter = (index - (len(data) - 1) / 2) * 0.008
        ax.plot((0 + jitter, 1 + jitter), (base, proposed), color=colour,
                alpha=0.72, linewidth=1.55, zorder=1)
    boxes = ax.boxplot((pgpl, cepg), positions=(0, 1), widths=0.42,
                       patch_artist=True, showfliers=False,
                       medianprops={'color': '#13233B', 'linewidth': 1.6},
                       whiskerprops={'color': '#64748B'}, capprops={'color': '#64748B'})
    for patch, colour in zip(boxes['boxes'], (COLORS['PGPL'], COLORS['C-EPG'])):
        patch.set_facecolor(colour)
        patch.set_alpha(0.28)
        patch.set_edgecolor(colour)
        patch.set_linewidth(1.4)
    ax.scatter(np.full(len(pgpl), 0), pgpl, s=34, color=COLORS['PGPL'],
               edgecolor='white', linewidth=0.6, zorder=3)
    ax.scatter(np.full(len(cepg), 1), cepg, s=34, color=COLORS['C-EPG'],
               edgecolor='white', linewidth=0.6, zorder=3)
    ax.set_xticks((0, 1), ('PGPL\n(no CPA)', 'PGPL + C-EPG\n(with CPA)'))
    ax.set_ylabel('Overall accuracy (%)')
    ax.set_title(f'({letter}) {dataset}: {len(data)} matched runs', loc='left', fontweight='bold')
    ax.grid(axis='y', color='#E2E8F0', linewidth=0.8)
    ax.spines[['top', 'right']].set_visible(False)


def plot_revised_figure3(rows: list[dict]) -> None:
    """A unified lollipop/forest design for the final manuscript Figure 3."""
    def paired_oa_change(dataset: str) -> tuple[list[dict], np.ndarray]:
        paired = pairs(rows, dataset)
        changes = np.asarray([item['C-EPG']['oa'] - item['PGPL']['oa'] for item in paired]) * 100
        return paired, changes

    def lollipop(ax, dataset: str, letter: str, show_seed_groups: bool) -> None:
        paired, changes = paired_oa_change(dataset)
        positions = np.arange(len(changes))
        colours = np.where(changes >= 0, '#0B8F6A', '#C85347')
        if show_seed_groups:
            for start, shade in zip((0, 5, 10), ('#F4F8FB', '#FFFFFF', '#F4F8FB')):
                ax.axvspan(start - 0.5, start + 4.5, color=shade, zorder=0)
            for boundary in (4.5, 9.5):
                ax.axvline(boundary, color='#C7D3DF', linewidth=1.0, linestyle='--', zorder=1)
        ax.axhline(0, color='#40566D', linewidth=1.15, zorder=2)
        ax.vlines(positions, 0, changes, color=colours, linewidth=2.0, zorder=3)
        ax.scatter(positions, changes, s=54, color=colours, edgecolor='white', linewidth=0.8, zorder=4)
        mean, half = mean_ci(changes)
        ax.axhline(mean, color='#0B8F6A', linewidth=1.2, linestyle=':', zorder=2)
        ax.text(0.985, 0.06, f'Mean: {mean:+.2f} pp\n95% CI: [{mean-half:+.2f}, {mean+half:+.2f}]',
                transform=ax.transAxes, ha='right', va='bottom', fontsize=8.5,
                bbox={'boxstyle': 'round,pad=0.36', 'facecolor': 'white', 'edgecolor': '#B9C6D3'})
        labels = [str(item['split']) for item in paired]
        ax.set_xticks(positions, labels, rotation=45 if len(labels) > 6 else 0,
                      ha='right' if len(labels) > 6 else 'center')
        ax.set_xlabel('Matched data split')
        ax.set_ylabel(r'$\Delta$OA (percentage points)')
        title = f'({letter}) {dataset}: 15 matched runs across three model seeds' if show_seed_groups else f'({letter}) {dataset}: 5 matched runs'
        ax.set_title(title, loc='left', fontweight='bold')
        ax.grid(axis='y', color='#DEE7EF', linewidth=0.8, zorder=1)
        ax.spines[['top', 'right']].set_visible(False)

    fig = plt.figure(figsize=(13.4, 8.7))
    grid = fig.add_gridspec(2, 2, height_ratios=(0.94, 1.06), width_ratios=(1.55, 1),
                            hspace=0.42, wspace=0.30)
    lollipop(fig.add_subplot(grid[0, 0]), 'MUUFL', 'a', show_seed_groups=True)
    lollipop(fig.add_subplot(grid[0, 1]), 'Trento', 'b', show_seed_groups=False)

    ax = fig.add_subplot(grid[1, :])
    entries = []
    for dataset in ('MUUFL', 'Trento'):
        paired = pairs(rows, dataset)
        for metric, label in (('oa', 'OA'), ('aa', 'AA'), ('kappa', 'Kappa')):
            change = np.asarray([item['C-EPG'][metric] - item['PGPL'][metric] for item in paired]) * 100
            mean, half = mean_ci(change)
            entries.append((f'{dataset} — {label}', mean, half))
    positions = np.arange(len(entries))[::-1]
    for position, (label, mean, half) in zip(positions, entries):
        excludes_zero = mean - half > 0 or mean + half < 0
        colour = '#0B8F6A' if mean >= 0 else '#C85347'
        ax.errorbar(mean, position, xerr=half, fmt='o', color=colour, ecolor=colour,
                    markerfacecolor=colour if excludes_zero else 'white', markeredgewidth=2.0,
                    markersize=8, capsize=4, linewidth=1.8, zorder=3)
        ax.text(mean + half + 0.38, position, f'{mean:+.2f}', va='center', fontsize=8.4)
    ax.axvline(0, color='#64748B', linewidth=1.1, zorder=0)
    ax.axhline(2.5, color='#CBD5E1', linewidth=1.0, linestyle='--', zorder=0)
    ax.set_yticks(positions, [item[0] for item in entries])
    ax.set_xlabel('Paired change: competitive PGPL − no-CPA PGPL (percentage points)')
    ax.set_title('(c) Mean paired effect across metrics (95% CI)', loc='left', fontweight='bold')
    ax.grid(axis='x', color='#E2E8F0', linewidth=0.8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.text(0.985, 1.025, 'Filled marker: 95% CI excludes zero   |   Open marker: 95% CI crosses zero',
            transform=ax.transAxes, ha='right', va='bottom', fontsize=8.5, color='#40566D')
    fig.subplots_adjust(left=0.075, right=0.985, top=0.95, bottom=0.08)
    save(fig, 'fig3_revised_paired_effects')


def main() -> None:
    setup()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = collect()
    with (OUT / 'paired_results.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=('dataset', 'model_seed', 'split', 'method', 'oa', 'aa', 'kappa'))
        writer.writeheader()
        writer.writerows(rows)
    plot_revised_figure3(rows)
    print('Figure 3 assets written to: ' + str(OUT))


if __name__ == '__main__':
    main()
