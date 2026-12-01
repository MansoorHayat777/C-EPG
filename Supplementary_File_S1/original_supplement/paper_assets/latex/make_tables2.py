"""Regenerate tregime.tex (per-split mechanism), t4.tex (instance-pooled disputed rules) and tcm.tex (class-level, matched budget)."""
import csv
import io

BS = '\\'
A = '../analysis/'


def rd(name):
    return list(csv.DictReader(open(A + name, encoding='utf-8')))


def signed(x, nd=1):
    return f'+{x:.{nd}f}' if x >= 0 else f'$-${abs(x):.{nd}f}'


# ---- per-split mechanism table
mech = rd('mechanism_per_split.csv')
reg = rd('overlap_regime.csv')
lines = [BS + 'begin{tabular}{llccccrr}', BS + 'toprule',
         'Dataset & Split & $\\Omega$ (\\%) & Non-min.\\ (\\%) & Pool agr. & $\\Delta$Purity & $\\Delta$OA$_{10}$ & $\\Delta$OA$_{5}$ ' + BS + BS, BS + 'midrule']
prev = None
for m in mech:
    r = [x for x in reg if x['dataset'] == m['dataset'] and x['split'] == m['split']][0]
    if prev and m['dataset'] != prev:
        lines.append(BS + 'midrule')
    prev = m['dataset']
    lines.append(f"{m['dataset']} & {m['split']} & {float(m['omega_pct']):.2f} & {float(m['nonminimal_pct_10']):.1f} & {100*float(r['agree_10']):.1f}\\% & "
                 f"{signed(float(m['d_purity_pp_10']))} & {signed(float(m['d_oa_10']))} & {signed(float(m['d_oa_5']))} " + BS + BS)
lines += [BS + 'bottomrule', BS + 'end{tabular}']
io.open('tables/tregime.tex', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')

# ---- pooled disputed-rule table
P = rd('pooled_mechanism.csv')
lines = [BS + 'begin{tabular}{lrccccc}', BS + 'toprule',
         'Dataset & Disputed & Last & First & Random & Min-score & True class ' + BS + BS, BS + 'midrule']
for r in [x for x in P if x['kind'] == 'disputed_rules']:
    lines.append(f"{r['dataset']} & {int(float(r['n'])):,} & {100*float(r['last_writer']):.1f}\\% & {100*float(r['first_writer']):.1f}\\% & "
                 f"{100*float(r['random_claimant']):.1f}\\% & {100*float(r['min_score']):.1f}\\% & {100*float(r['true_class_among_claimants']):.1f}\\% " + BS + BS)
lines += [BS + 'bottomrule', BS + 'end{tabular}']
io.open('tables/t4.tex', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')

# ---- class-level table at matched budget (rho = 10%)
C = [r for r in rd('class_matched.csv') if r['rho_pct'] == '10']
lines = [BS + 'begin{tabular}{llcccc}', BS + 'toprule',
         'Dataset & Class & $\\Delta$Acc & Pool ind.$\\rightarrow$comp. & Purity ind.$\\rightarrow$comp. & Multi-claimed ' + BS + BS, BS + 'midrule']
prev = None
for r in C:
    if prev and r['dataset'] != prev:
        lines.append(BS + 'midrule')
    prev = r['dataset']
    lines.append(f"{r['dataset']} & {r['class']} & {signed(float(r['d_acc']))} & {float(r['pool_ind']):.0f}$\\rightarrow${float(r['pool_comp']):.0f} & "
                 f"{float(r['pur_ind']):.2f}$\\rightarrow${float(r['pur_comp']):.2f} & {100*float(r['multi']):.0f}\\% " + BS + BS)
lines += [BS + 'bottomrule', BS + 'end{tabular}']
io.open('tables/tcm.tex', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
# ---- margin table
M = [r for r in rd('margin_bins.csv') if r['margin_tercile'] in ('small', 'medium', 'large')]
lines = [BS + 'begin{tabular}{llrccc}', BS + 'toprule',
         'Dataset & Margin & Instances & Rules disagree & Owner correct & Last-writer correct ' + BS + BS, BS + 'midrule']
prev = None
for r in M:
    if prev and r['dataset'] != prev:
        lines.append(BS + 'midrule')
    prev = r['dataset']
    lines.append(f"{r['dataset']} & {r['margin_tercile']} & {int(float(r['n'])):,} & {100*float(r['order_rule_differs_from_owner']):.1f}\% & "
                 f"{100*float(r['acc_owner_min_score']):.1f}\% & {100*float(r['acc_last_writer']):.1f}\% " + BS + BS)
lines += [BS + 'bottomrule', BS + 'end{tabular}']
io.open('tables/tmargin.tex', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
print('ok')
