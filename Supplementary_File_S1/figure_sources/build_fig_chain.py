"""Measured mechanism chain, six cards in two rows.

Content and numbers are those of the recreated chain figure (and of the original
fig_chain.tex); the canvas is drawn at print size (5.5 in text width) so the text
is 6-8 pt in the compiled paper, and s_ik is called a cost, as in the manuscript.
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = Path(__file__).resolve().parent
plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans', 'pdf.fonttype': 42})
FW, FH = 5.5, 2.52
fig, ax = plt.subplots(figsize=(FW, FH))
ax.set_xlim(0, FW); ax.set_ylim(0, FH); ax.set_aspect('equal'); ax.axis('off')
blue, orange, gray, ink = '#2465A6', '#C85B27', '#4B5563', '#202A36'
pastelblue, pastelorange, pale = '#EDF5FD', '#FFF4EC', '#F9FBFE'
GAP = 0.20; W = (FW - 2 * GAP - 0.04) / 3; H = 1.10
xs = [0.02 + i * (W + GAP) for i in range(3)]
HT = 0.90
ybot = 0.17; ytop = ybot + H + 0.24
LH = 0.137

def txt(x, y, s, size=6.1, color=ink, bold=False, ha='left', va='top'):
    ax.text(x, y, s, fontsize=size, color=color, weight='bold' if bold else 'normal', ha=ha, va=va)

def card(col, row, num, title, status, lines, accent=blue):
    x = xs[col]; y = ytop if row == 0 else ybot; H = HT if row == 0 else 1.10
    fill = pastelorange if num == 4 else pastelblue if num in (5, 6) else pale
    ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle='round,pad=0,rounding_size=0.05', linewidth=.8,
                                edgecolor=accent if num == 4 else '#ADB5C1', facecolor=fill, zorder=2))
    txt(x + .07, y + H - .06, status, size=4.8, color=accent, bold=True)
    txt(x + .07, y + H - .16, f'{num}. {title}', size=7.4, bold=True)
    ax.plot([x + .06, x + W - .06], [y + H - .33, y + H - .33], color='#DAE0E9', lw=.6, zorder=3)
    ly = y + H - .39
    for text, color, bold in lines:
        txt(x + .07, ly, text, color=color, bold=bold); ly -= LH

def arrow(p, q, color='#6D7480', route=None):
    opts = dict(arrowstyle='-|>', mutation_scale=7, color=color, lw=1.0, zorder=1, shrinkA=0, shrinkB=0)
    pts = [p] + (route or []) + [q]
    for j, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
        if j == len(pts) - 2: ax.add_patch(FancyArrowPatch(a, b, **opts))
        else: ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=1.0, zorder=1, solid_capstyle='round')

S = '  |  '
card(0, 0, 1, 'Overlapping claims', 'MEASURED', [
    ('Overlap rate $\\Omega$', ink, True),
    ('MUUFL 42.4%' + S + 'Trento 4.0%', ink, False),
    ('Trento range by split: 0.01–11.6%', gray, False)])
card(1, 0, 2, 'Affected instances', 'MEASURED', [
    ('More than one claimant, $|\\mathcal{A}_i|>1$', ink, False),
    ('MUUFL 52,519' + S + 'Trento 1,879', ink, True),
    ('Instances pooled over five splits', gray, False)])
card(2, 0, 3, 'Independent ownership', 'MEASURED', [
    ('Non-minimal: 1,111' + S + '96', ink, False),
    ('Admitted label correct: 21%' + S + '5%', ink, False),
    ('Min-cost owner correct: 44%' + S + '95%', ink, False)])
card(0, 1, 4, 'Competitive ownership', 'STRUCTURAL', [
    ('Unique, disjoint, order-invariant', ink, True),
    ('Claimant-wise minimum cost', ink, False),
    ('Same as independent if $\\Omega=0$', ink, False),
    ('Consistency, not correctness', gray, False)], accent=orange)
card(1, 1, 5, 'Initial-pool change', 'EMPIRICAL', [
    ('Removed: 33%' + S + '3.7% of pool', ink, False),
    ('Removed correct: 52%' + S + '24%', ink, False),
    ('Retained correct: 74%' + S + '99%', ink, False),
    ('Relabeled: 1.0%' + S + '0%', ink, False),
    ('Purity gain: +7.0' + S + '+2.5 pp', blue, True)])
card(2, 1, 6, 'Downstream OA', 'EMPIRICAL', [
    ('Competitive − independent', ink, False),
    ('MUUFL +4.60 pp (5/5 splits)', blue, True),
    ('Trento +3.69 pp (3/5 splits)', blue, True),
    ('Five splits, one model seed', gray, False)])
for i in range(2):
    arrow((xs[i] + W + .02, ytop + HT / 2), (xs[i + 1] - .02, ytop + HT / 2))
    arrow((xs[i] + W + .02, ybot + H / 2), (xs[i + 1] - .02, ybot + H / 2), color=orange if i == 0 else blue)
ry = ybot + H + 0.12
arrow((xs[2] + W / 2, ytop - .015), (xs[0] + W / 2, ybot + H + .015), color=orange,
      route=[(xs[2] + W / 2, ry), (xs[0] + W / 2, ry)])
txt(FW / 2, .06, 'Values are MUUFL  |  Trento, five splits pooled, $\\rho=10\\%$', size=5.6, color=gray, ha='center', va='center')
fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
fig.savefig(HERE.parent / 'fig2_mechanism_chain.pdf', facecolor='white')
fig.savefig(HERE / 'fig2_mechanism_chain_preview.png', dpi=220, facecolor='white')
