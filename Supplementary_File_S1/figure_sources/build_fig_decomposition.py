"""Ownership-versus-budget decomposition (2x2 design), two panels side by side.

Same data, colours and markers as the portrait version; laid out at print size
(5.5 in text width) so that every label is >= 7 pt in the compiled paper.
Reads the archived summary.json files in source_experiment_summaries.zip.
"""
from pathlib import Path
import zipfile, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / 'source_experiment_summaries.zip'
SPLITS = (42, 123, 2021, 3407, 9999)
CONDITIONS = {
    'MUUFL': {'ind10': 'pgpl_baseline', 'ind05': 'epg_topk_005',
              'comp10': 'competitive_epg_topk_010', 'comp05': 'competitive_epg_topk_005'},
    'Trento': {'ind10': 'pgpl_baseline', 'ind05': 'epg_topk_005',
               'comp10': 'competitive_epg_topk_010', 'comp05': 'competitive_epg'},
}

def load():
    out = {}
    with zipfile.ZipFile(ARCHIVE) as z:
        for ds, names in CONDITIONS.items():
            out[ds] = {}
            for short, method in names.items():
                out[ds][short] = np.asarray([
                    float(json.loads(z.read(
                        f'results/experiments/{ds.lower()}_inductive_v1_{method}_split{s}/{ds}/summary.json'))['oa']) * 100
                    for s in SPLITS])
    return out

DATA = load()
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'pdf.fonttype': 42,
                     'axes.spines.top': False, 'axes.spines.right': False})
slate, orange, grid, ink = '#5f7794', '#cb6140', '#e8ebee', '#28333b'
labels = ['Budget\n(indep.)', 'Budget\n(compet.)', 'Ownership\n($\\rho$=10%)', 'Ownership\n($\\rho$=5%)']
fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.95))
for idx, ds in enumerate(('MUUFL', 'Trento')):
    d, ax = DATA[ds], axes[idx]
    groups = [d['ind05'] - d['ind10'], d['comp05'] - d['comp10'],
              d['comp10'] - d['ind10'], d['comp05'] - d['ind05']]
    vals = np.concatenate(groups)
    ax.set_ylim(np.floor((vals.min() - 1.5) / 5) * 5, np.ceil((vals.max() + 1.5) / 5) * 5)
    ax.set_xlim(-.5, 3.5)
    ax.grid(axis='y', color=grid, linewidth=.7, zorder=0)
    ax.axhline(0, color='#65717c', linewidth=.9, zorder=1)
    for j, v in enumerate(groups):
        col = slate if j < 2 else orange
        ax.scatter(j + np.array([-.16, -.08, 0, .08, .16]), v, s=17, marker='D' if j < 2 else 'o',
                   c=col, edgecolors='white', linewidths=.4, zorder=3)
        m = float(v.mean())
        ax.hlines(m, j - .3, j + .3, color=col, lw=1.8, zorder=4)
        ax.text(j, 1.0, f'{m:+.1f}', transform=ax.get_xaxis_transform(), va='bottom', ha='center',
                fontsize=7.5, color=col, fontweight='bold')
        print(ds, labels[j].replace('\n', ' '), f'{m:+.2f}')
    ax.set_xticks(range(4), labels)
    ax.tick_params(axis='x', pad=3, labelsize=7, length=0)
    ax.tick_params(axis='y', labelsize=7.5, length=0)
    ax.set_title(f'({"ab"[idx]}) {ds}', loc='left', pad=13, fontsize=8.5, fontweight='bold', color=ink)
    if idx == 0:
        ax.set_ylabel('Change in overall accuracy (pp)', fontsize=7.5)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#b9c1c8')
handles = [Line2D([], [], marker='D', linestyle='', markersize=4, color=slate, label='Admission-budget effect'),
           Line2D([], [], marker='o', linestyle='', markersize=4, color=orange, label='Ownership-resolution effect'),
           Line2D([], [], linestyle='-', color=ink, lw=1.8, label='Five-split mean (value above panel)')]
fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, 1.0), ncol=3, fontsize=7,
           frameon=False, handletextpad=.4, columnspacing=1.2)
fig.subplots_adjust(left=.085, right=.985, bottom=.2, top=.745, wspace=.17)
fig.savefig(HERE.parent / 'fig4_decomposition.pdf', facecolor='white')
fig.savefig(HERE / 'fig4_decomposition_preview.png', dpi=200, facecolor='white')
