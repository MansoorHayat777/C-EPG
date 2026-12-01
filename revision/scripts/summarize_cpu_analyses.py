"""Summarise electronics_revision/results/pools*.csv and classwise*.csv into per-comment tables.

Usage: python summarize_cpu_analyses.py [--tag _norf]
Writes electronics_revision/results/SUMMARY{tag}.md
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / 'electronics_revision' / 'results'


def tci(d):
    d = np.asarray(d, float)
    if len(d) < 2:
        return float(d.mean()) if len(d) else float('nan'), float('nan'), float('nan')
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    h = stats.t.ppf(0.975, len(d) - 1) * se
    return m, m - h, m + h


def fmt(m, lo=None, hi=None, nd=2):
    if lo is None or np.isnan(lo):
        return f'{m:+.{nd}f}'
    return f'{m:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    rows = list(csv.DictReader(open(RES / f'pools{a.tag}.csv', encoding='utf-8')))
    has_rf = 'RF_OA' in rows[0] and rows[0]['RF_OA'] != ''
    key = lambda r: (r['dataset'], r['rho'], r['analysis'], r['variant'], r['rule'])
    g = defaultdict(dict)
    for r in rows:
        g[key(r)][int(r['split'])] = r
    out = []
    P = out.append

    def val(r, f):
        return float(r[f]) * (100 if f == 'purity' else 1)

    # ------------------------------------------------------------------ lambda
    P('## R1.3 Modality weight lambda: independent vs competitive (5 dev splits)\n')
    P('Purity in %, mean over splits. dPur = competitive - independent (paired, 95% t-CI over splits).'
      + (' RF = Random Forest on the initial pool, OA %, 3 forest seeds.' if has_rf else '') + '\n')
    hdr = '| Dataset | rho | lambda | Pur indep | Pur comp | dPur comp-indep | changed pairs vs default (indep / comp) |'
    if has_rf:
        hdr += ' RF indep | RF comp | dRF comp-indep | dRF comp-post |'
    P(hdr)
    P('|' + '---|' * (hdr.count('|') - 1))
    lam_order = ['0', '0.01', '0.04', '0.1', '0.25', '0.5', '1', '2', '4', '10', 'inf']
    sens = defaultdict(lambda: defaultdict(list))
    for ds in ('MUUFL', 'Trento'):
        for rho in ('0.05', '0.1'):
            for lam in lam_order:
                v = f'lambda={lam}'
                gi, gc, gp = (g.get((ds, rho, 'lambda', v, r), {}) for r in ('independent', 'competitive', 'post_admission'))
                sp = sorted(set(gi) & set(gc))
                if not sp:
                    continue
                pi = [val(gi[s], 'purity') for s in sp]
                pc = [val(gc[s], 'purity') for s in sp]
                d = tci(np.array(pc) - np.array(pi))
                ci = np.mean([int(gi[s]['pairs_changed_vs_ref']) for s in sp])
                cc = np.mean([int(gc[s]['pairs_changed_vs_ref']) for s in sp])
                line = f'| {ds} | {rho} | {lam} | {np.mean(pi):.1f} | {np.mean(pc):.1f} | {fmt(*d, nd=1)} | {ci:.0f} / {cc:.0f} |'
                sens[(ds, rho, 'independent')]['pur'].append(np.mean(pi))
                sens[(ds, rho, 'competitive')]['pur'].append(np.mean(pc))
                if has_rf:
                    ri = [val(gi[s], 'RF_OA') for s in sp]
                    rc = [val(gc[s], 'RF_OA') for s in sp]
                    rp = [val(gp[s], 'RF_OA') for s in sp]
                    line += f' {np.mean(ri):.2f} | {np.mean(rc):.2f} | {fmt(*tci(np.array(rc) - np.array(ri)))} | {fmt(*tci(np.array(rc) - np.array(rp)))} |'
                    sens[(ds, rho, 'independent')]['rf'].append(np.mean(ri))
                    sens[(ds, rho, 'competitive')]['rf'].append(np.mean(rc))
                    sens[(ds, rho, 'post_admission')]['rf'].append(np.mean(rp))
                P(line)
    P('\nSensitivity summary (range = max - min over the lambda grid of the split-mean):\n')
    for k, v in sens.items():
        s = f'- {k[0]} rho={k[1]} {k[2]}: purity range {max(v["pur"]) - min(v["pur"]):.1f} pp' if v['pur'] else f'- {k}'
        if v.get('rf'):
            s += f'; RF OA range {max(v["rf"]) - min(v["rf"]):.2f} pp, SD {np.std(v["rf"]):.2f}'
        P(s)

    # ------------------------------------------------------------------ ties
    P('\n## R1.1 Tie-breaking (exact ties and epsilon-near ties)\n')
    P('q = fraction of contested instances whose cost margin is treated as a tie (q=0: exact ties only).'
      ' Changed = (instance,label) pairs differing from the submitted competitive pool.\n')
    hdr = '| Dataset | rho | q | rule | tied inst. | pool | purity | changed |'
    if has_rf:
        hdr += ' RF OA | dRF vs submitted |'
    P(hdr)
    P('|' + '---|' * (hdr.count('|') - 1))
    for ds in ('MUUFL', 'Trento'):
        for rho in ('0.05', '0.1'):
            base = g.get((ds, rho, 'default', 'lambda=0.04', 'competitive'), {})
            for q in ('0.0', '0.01', '0.05', '0.1', '0.25'):
                for rule in ('smaller_index', 'larger_index', 'random', 'secondary_sam', 'abstain'):
                    if rule == 'random':
                        reps = [g.get((ds, rho, 'tie_break', f'q={q}', f'random_{i}'), {}) for i in range(3)]
                        sp = sorted(set.intersection(*[set(x) for x in reps])) if all(reps) else []
                        if not sp:
                            continue
                        get = lambda f, s: np.mean([val(x[s], f) for x in reps])
                    else:
                        x = g.get((ds, rho, 'tie_break', f'q={q}', rule), {})
                        sp = sorted(x)
                        if not sp:
                            continue
                        get = (lambda x: (lambda f, s: val(x[s], f)))(x)
                    tied = np.mean([get('n_tied_instances', s) for s in sp])
                    line = (f'| {ds} | {rho} | {q} | {rule} | {tied:.0f} | {np.mean([get("pool_size", s) for s in sp]):.0f} | '
                            f'{np.mean([get("purity", s) for s in sp]):.2f} | {np.mean([get("pairs_changed_vs_ref", s) for s in sp]):.0f} |')
                    if has_rf:
                        d = [get('RF_OA', s) - val(base[s], 'RF_OA') for s in sp]
                        line += f' {np.mean([get("RF_OA", s) for s in sp]):.2f} | {fmt(*tci(d))} |'
                    P(line)

    # ------------------------------------------------------------------ joint reference / class norm
    for analysis, title in (('joint_reference', 'R3.4 Joint multimodal reference (same seed for both modalities)'),
                            ('class_norm', 'R3.5 Class-dependent cost normalisation (competitive only; independent pool unchanged by construction)')):
        P(f'\n## {title}\n')
        hdr = '| Dataset | rho | variant | rule | pool | purity | dPur vs submitted | changed |'
        if has_rf:
            hdr += ' RF OA | dRF vs submitted |'
        P(hdr)
        P('|' + '---|' * (hdr.count('|') - 1))
        for ds in ('MUUFL', 'Trento'):
            for rho in ('0.05', '0.1'):
                variants = sorted({k[3] for k in g if k[:3] == (ds, rho, analysis)})
                for v in variants:
                    for rule in ('independent', 'competitive'):
                        x = g.get((ds, rho, analysis, v, rule), {})
                        if not x:
                            continue
                        base = g[(ds, rho, 'default', 'lambda=0.04', rule)]
                        sp = sorted(x)
                        dp = [val(x[s], 'purity') - val(base[s], 'purity') for s in sp]
                        line = (f'| {ds} | {rho} | {v} | {rule} | {np.mean([val(x[s], "pool_size") for s in sp]):.0f} | '
                                f'{np.mean([val(x[s], "purity") for s in sp]):.2f} | {fmt(*tci(dp))} | '
                                f'{np.mean([val(x[s], "pairs_changed_vs_ref") for s in sp]):.0f} |')
                        if has_rf:
                            d = [val(x[s], 'RF_OA') - val(base[s], 'RF_OA') for s in sp]
                            line += f' {np.mean([val(x[s], "RF_OA") for s in sp]):.2f} | {fmt(*tci(d))} |'
                        P(line)

    # ------------------------------------------------------------------ defaults + imbalance
    P('\n## R1.2 Pool balance under the default costs (means over 5 splits)\n')
    hdr = '| Dataset | rho | rule | pool | purity | empty classes | max/min class count | normalised entropy |'
    if has_rf:
        hdr += ' RF OA |'
    P(hdr)
    P('|' + '---|' * (hdr.count('|') - 1))
    for ds in ('MUUFL', 'Trento'):
        for rho in ('0.05', '0.1'):
            for rule in ('independent', 'post_admission', 'competitive'):
                x = g[(ds, rho, 'default', 'lambda=0.04', rule)]
                sp = sorted(x)
                line = (f'| {ds} | {rho} | {rule} | {np.mean([val(x[s], "pool_size") for s in sp]):.0f} | '
                        f'{np.mean([val(x[s], "purity") for s in sp]):.2f} | {np.mean([val(x[s], "empty_classes") for s in sp]):.1f} | '
                        f'{np.mean([val(x[s], "imbalance_max_min") for s in sp]):.1f} | {np.mean([val(x[s], "norm_entropy") for s in sp]):.3f} |')
                if has_rf:
                    line += f' {np.mean([val(x[s], "RF_OA") for s in sp]):.2f} |'
                P(line)

    crow = list(csv.DictReader(open(RES / f'classwise{a.tag}.csv', encoding='utf-8')))
    P('\n## R1.2 Contested instances per class before admission (sum over 5 splits) and admitted counts at rho=10% (mean per split)\n')
    P('| Dataset | class | candidates | contested | won | lost | won correct | lost but truly this class | owned | admitted indep | admitted comp | purity indep | purity comp |')
    P('|' + '---|' * 13)
    for ds in ('MUUFL', 'Trento'):
        pre = [r for r in crow if r['dataset'] == ds and r.get('candidates')]
        adm = [r for r in crow if r['dataset'] == ds and r.get('admitted') and r['rho'] == '0.1']
        for k in sorted({int(r['class']) for r in pre}):
            pk = [r for r in pre if int(r['class']) == k]
            s = lambda f: sum(int(r[f]) for r in pk)
            ai = [r for r in adm if int(r['class']) == k and r['rule'] == 'independent']
            ac = [r for r in adm if int(r['class']) == k and r['rule'] == 'competitive']
            mp = lambda rs: np.mean([float(r['admitted_purity']) for r in rs if r['admitted_purity'] != '']) * 100 if any(r['admitted_purity'] != '' for r in rs) else float('nan')
            P(f'| {ds} | {k} | {s("candidates")} | {s("contested")} | {s("contested_won")} | {s("contested_lost")} | '
              f'{s("contested_won_true")} | {s("contested_lost_true")} | {s("owned")} | '
              f'{np.mean([int(r["admitted"]) for r in ai]):.0f} | {np.mean([int(r["admitted"]) for r in ac]):.0f} | {mp(ai):.1f} | {mp(ac):.1f} |')
    (RES / f'SUMMARY{a.tag}.md').write_text('\n'.join(out) + '\n', encoding='utf-8')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
