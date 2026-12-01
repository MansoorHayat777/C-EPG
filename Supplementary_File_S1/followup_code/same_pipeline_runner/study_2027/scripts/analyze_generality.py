"""Analysis of the CPU generality experiments (rules in analysis_plans/GENERALITY_PLAN.md).

Reads study_2027/results/generality/runs/**.json and writes
  study_2027/tables/extensions/GENERALITY_RUNS.csv
  study_2027/tables/extensions/GENERALITY_PAIRED.csv
  study_2027/reports/GENERALITY.md
"""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'study_2027'
GEN = OUT / 'results' / 'generality'
PLAN = OUT / 'analysis_plans' / 'GENERALITY_PLAN.md'
TABLES = OUT / 'tables' / 'extensions'
REPORT = OUT / 'reports' / 'GENERALITY.md'
P = 'pre_admission_competitive'
POST = 'post_admission_min_score'
IND = 'independent'
CCMI = 'class_count_matched_independent'
BUDGETS = ('budget_proportional_independent', 'budget_uniform_independent',
           'budget_uncontested_independent')
CELL = ['experiment', 'learner', 'suite', 'dataset', 'rho']
SUITE_ORDER = {'original': 0, 'confirmation': 1, 'raw_data': 2}
DS_ORDER = {'MUUFL': 0, 'Trento': 1, 'Houston': 2}
PRIMARY = {(P, POST), (P, IND)}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_runs():
    rows = [json.loads(p.read_text(encoding='utf-8')) for p in sorted((GEN / 'runs').rglob('*.json'))]
    df = pd.DataFrame(rows)
    df['rho'] = df['rho'].astype(float)
    return df


def paired(a, b):
    """a, b: Series indexed by split. Returns contrast summary a - b."""
    common = sorted(set(a.dropna().index) & set(b.dropna().index), key=int)
    d = np.array([a[s] - b[s] for s in common], dtype=float) * 100.0
    n = len(d)
    res = {'n': n, 'splits': ';'.join(str(s) for s in common),
           'per_split_pp': ';'.join(f'{x:+.2f}' for x in d)}
    if n == 0:
        return {**res, 'mean_pp': math.nan, 'sd_pp': math.nan, 'ci_lo': math.nan, 'ci_hi': math.nan,
                'wins': 0, 'losses': 0, 'ties': 0, 'wilcoxon_p': math.nan}
    mean = float(d.mean())
    res.update(mean_pp=mean, wins=int((d > 0).sum()), losses=int((d < 0).sum()),
               ties=int((d == 0).sum()))
    if n >= 2:
        sd = float(d.std(ddof=1))
        half = float(stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n))
        res.update(sd_pp=sd, ci_lo=mean - half, ci_hi=mean + half)
    else:
        res.update(sd_pp=math.nan, ci_lo=math.nan, ci_hi=math.nan)
    p = math.nan
    if np.any(d != 0):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                p = float(stats.wilcoxon(d, alternative='two-sided', method='exact').pvalue)
            except ValueError:
                p = math.nan
    res['wilcoxon_p'] = p
    return res


def verdict(r):
    if r['n'] < 2 or not np.isfinite(r['ci_lo']):
        return 'NOT EVALUABLE'
    if r['ci_lo'] > 0:
        return 'SUPPORTS'
    if r['ci_hi'] < 0:
        return 'AGAINST'
    return 'INCONCLUSIVE'


def fmt(x, nd=2):
    return '' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{x:.{nd}f}'


def cell_key(c):
    e, l, s, d, r = c
    return (e, {'RF': 0, 'SVM': 1}[l], SUITE_ORDER[s], DS_ORDER[d], r)


def main():
    df = load_runs()
    TABLES.mkdir(parents=True, exist_ok=True)
    cols = ['experiment', 'suite', 'dataset', 'split', 'rho', 'method', 'learner', 'learner_seed',
            'OA', 'AA', 'pool_size', 'pool_purity', 'gt_labelled_share', 'pool_hash', 'n_train',
            'n_test', 'fit_s', 'predict_s', 'fit_key']
    df.sort_values(['experiment', 'suite', 'dataset', 'rho', 'split', 'method', 'learner',
                    'learner_seed'])[cols].to_csv(TABLES / 'GENERALITY_RUNS.csv', index=False)

    # Per-split values (L1: mean over learner seeds).
    split_df = df.groupby(CELL + ['split', 'method'], as_index=False).agg(
        OA=('OA', 'mean'), AA=('AA', 'mean'), OA_seed_range=('OA', lambda x: x.max() - x.min()),
        n_seeds=('OA', 'size'), pool_size=('pool_size', 'first'), pool_purity=('pool_purity', 'first'),
        gt_share=('gt_labelled_share', 'first'))

    paired_rows, verdicts, method_tables = [], [], {}
    for cell, g in split_df.groupby(CELL):
        oa = {m: gm.set_index('split')['OA'] for m, gm in g.groupby('method')}
        aa = {m: gm.set_index('split')['AA'] for m, gm in g.groupby('method')}
        method_tables[cell] = g.groupby('method').agg(
            OA=('OA', 'mean'), AA=('AA', 'mean'), n=('OA', 'size'), pool=('pool_size', 'mean'),
            purity=('pool_purity', 'mean'), gt_share=('gt_share', 'mean'))
        contrasts = [(P, m) for m in sorted(oa) if m != P] + [(CCMI, b) for b in BUDGETS]
        cres = {}
        for a, b in contrasts:
            if a not in oa or b not in oa:
                continue
            r = paired(oa[a], oa[b])
            ra = paired(aa[a], aa[b])
            cres[(a, b)] = r
            paired_rows.append({**dict(zip(CELL, cell)), 'method_a': a, 'method_b': b,
                                'metric': 'OA', **r, 'verdict': verdict(r) if (a, b) in PRIMARY else '',
                                'AA_mean_pp': ra['mean_pp'], 'AA_ci_lo': ra['ci_lo'],
                                'AA_ci_hi': ra['ci_hi'], 'AA_wins': ra['wins']})
        v = dict(zip(CELL, cell))
        for name, key in (('R1_vs_post', (P, POST)), ('R1_vs_independent', (P, IND))):
            r = cres.get(key)
            v[name] = verdict(r) if r else 'NOT EVALUABLE'
            v[name + '_mean'] = r['mean_pp'] if r else math.nan
            v[name + '_ci'] = (r['ci_lo'], r['ci_hi']) if r else (math.nan, math.nan)
            v[name + '_wins'] = f"{r['wins']}/{r['n']}" if r else ''
        r2 = [cres.get((a, b)) for a in (P, CCMI) for b in BUDGETS]
        if any(r is None or r['n'] < 2 for r in r2):
            v['R2'] = 'NOT EVALUABLE'
        else:
            v['R2'] = 'SUPPORTED' if all(r['ci_lo'] > 0 for r in r2) else 'NOT SUPPORTED'
        better = [b for b in BUDGETS if (P, b) in cres and cres[(P, b)]['n'] >= 2
                  and cres[(P, b)]['ci_hi'] < 0]
        v['R2_tag'] = ('budget control better: ' + ', '.join(better)) if better else ''
        v['R2_min_lo'] = min((r['ci_lo'] for r in r2 if r is not None and r['n'] >= 2), default=math.nan)
        v['R2_P_vs_budgets'] = '; '.join(
            f"{b.split('_')[1]} {cres[(P, b)]['mean_pp']:+.2f} [{fmt(cres[(P, b)]['ci_lo'])}, "
            f"{fmt(cres[(P, b)]['ci_hi'])}]" for b in BUDGETS if (P, b) in cres)
        v['R2_CCMI_vs_budgets'] = '; '.join(
            f"{b.split('_')[1]} {cres[(CCMI, b)]['mean_pp']:+.2f} [{fmt(cres[(CCMI, b)]['ci_lo'])}, "
            f"{fmt(cres[(CCMI, b)]['ci_hi'])}]" for b in BUDGETS if (CCMI, b) in cres)
        verdicts.append(v)

    pdf = pd.DataFrame(paired_rows)
    pdf.to_csv(TABLES / 'GENERALITY_PAIRED.csv', index=False)
    verdicts.sort(key=lambda v: cell_key(tuple(v[c] for c in CELL)))
    write_report(df, split_df, pdf, verdicts, method_tables)
    print(f'{len(df)} fits, {len(verdicts)} cells, {len(pdf)} contrasts')
    for v in verdicts:
        print(v['experiment'], v['learner'], v['suite'], v['dataset'], v['rho'], v['R1_vs_post'],
              fmt(v['R1_vs_post_mean']), v['R1_vs_independent'], fmt(v['R1_vs_independent_mean']),
              v['R2'], v['R2_tag'])


def write_report(df, split_df, pdf, verdicts, method_tables):
    plan_hash = sha256(PLAN)
    registered = (GEN / 'PLAN_SHA256.txt').read_text(encoding='utf-8').split()[0]
    equiv = json.loads((GEN / 'equivalence.json').read_text(encoding='utf-8'))
    L = []
    w = L.append
    w('# Generality beyond PGPL/EPG: CPU learner swap and generator swap\n')
    w('Pre-registered plan: `study_2027/analysis_plans/GENERALITY_PLAN.md`, sha256 at '
      f'registration `{registered}` (current file `{plan_hash}`'
      + (', unchanged' if plan_hash == registered else ', CHANGED: see amendments') + ').\n')
    w('Scripts: `study_2027/scripts/run_generality_cpu.py` (runner), '
      '`study_2027/scripts/analyze_generality.py` (this report). Tables: '
      '`study_2027/tables/extensions/GENERALITY_RUNS.csv` (one row per fit), '
      '`GENERALITY_PAIRED.csv` (every paired contrast).\n')
    w('## Design\n')
    w('* **Proposed (P)** = `pre_admission_competitive`. **post** = `post_admission_min_score`. '
      '**CCMI** = `class_count_matched_independent` (independent pool truncated to P\'s per-class '
      'counts). **Budget controls** = label-blind `budget_{proportional,uniform,uncontested}_independent`.')
    w('* **Features** (fixed, unsupervised): every HSI band and LiDAR channel z-scored over all '
      'image pixels, concatenated with 5x5 window means (reflect padding).')
    w('* **L1** = RandomForest (500 trees, max_features=sqrt, learner seeds 0,1,2; per split the '
      'mean over seeds). **L2** = RBF-SVM (C=100, gamma=scale, standardized features). '
      'Training = seed pixels + selected pseudo-labelled pixels; metrics on the protocol test mask.')
    w('* **E1 learner swap**: the cached EPG pools of every method in 60 cached folders '
      '(MUUFL rho 0.05-0.20, Trento and Houston rho 0.05/0.10, MUUFL confirmation, MUUFL/Trento '
      'raw-data), plus the three budget controls recomputed in memory with the '
      'build_budget_controls.py logic (identical to every cached budget file that exists).')
    w('* **E2 generator swap**: an RF (seed 0) trained on seeds only gives p_k(x); class k claims '
      'x if p_k(x) >= 2/K, cost 1 - p_k(x); the same selector code (selectors/common.py) and '
      'budget-control logic at rho 0.05 and 0.10; then L1 is trained on seeds + selected. '
      'Domains: submitted (GT-occupied, non-test, non-seed) for original and confirmation splits, '
      'and the label-blind raw-data domain (all valid non-test non-seed pixels) as its own suite.')
    w(f"* **Selector equivalence**: calling `select_pseudolabels` with the run_selector_analysis.py "
      f"configurations reproduced the cached EPG selection files exactly (ids and labels) in "
      f"{equiv['cells_all_matched']}/{equiv['cells']} cached folders "
      f"({equiv['files_matched']} files, {equiv['files_mismatched']} mismatches).\n")
    w('Reading rules (from the plan): R1 = P minus post (and P minus independent) OA, paired over '
      'splits, two-sided 95% t-interval (df = n-1): above zero SUPPORTS, below zero AGAINST, else '
      'INCONCLUSIVE. R2 = SUPPORTED only if both P and CCMI beat every budget control with 95% '
      'intervals above zero. No multiplicity correction.\n')

    w('## Verdicts (every cell)\n')
    w('OA differences in percentage points (mean [95% CI], wins/n).\n')
    w('| exp | learner | suite | dataset | rho | R1: P - post | verdict | R1: P - independent | verdict | R2 | P - budget controls (prop; unif; uncont) | CCMI - budget controls |')
    w('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for v in verdicts:
        a, b = v['R1_vs_post_ci'], v['R1_vs_independent_ci']
        w(f"| {v['experiment']} | {v['learner']} | {v['suite']} | {v['dataset']} | {v['rho']:.2f} | "
          f"{fmt(v['R1_vs_post_mean'])} [{fmt(a[0])}, {fmt(a[1])}] {v['R1_vs_post_wins']} | {v['R1_vs_post']} | "
          f"{fmt(v['R1_vs_independent_mean'])} [{fmt(b[0])}, {fmt(b[1])}] {v['R1_vs_independent_wins']} | "
          f"{v['R1_vs_independent']} | {v['R2']}{' (' + v['R2_tag'] + ')' if v['R2_tag'] else ''} | "
          f"{v['R2_P_vs_budgets']} | {v['R2_CCMI_vs_budgets']} |")
    w('')
    tally = {}
    for v in verdicts:
        for k in ('R1_vs_post', 'R1_vs_independent', 'R2'):
            tally.setdefault((v['experiment'], k), {}).setdefault(v[k], 0)
            tally[(v['experiment'], k)][v[k]] += 1
    w('Tally:\n')
    for (e, k), t in sorted(tally.items()):
        w(f"* {e} {k}: " + ', '.join(f'{name} {n}' for name, n in sorted(t.items())))
    w('')

    w('## Paired contrasts of P against every method (OA, pp)\n')
    w('Exact two-sided Wilcoxon signed-rank p (n = 5 gives a minimum of 0.0625). Per-split values in split order.\n')
    for cell in sorted(method_tables, key=cell_key):
        sub = pdf[(pdf[CELL] == pd.Series(cell, index=CELL)).all(axis=1)]
        w(f"### {cell[0]} / {cell[1]} / {cell[2]} / {cell[3]} / rho {cell[4]:.2f}\n")
        mt = method_tables[cell]
        w('| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |')
        w('|---|---|---|---|---|---|---|')
        for m, r in mt.sort_values('OA', ascending=False).iterrows():
            w(f"| {m} | {100 * r.OA:.2f} | {100 * r.AA:.2f} | {int(r.n)} | {r.pool:.0f} | "
              f"{fmt(100 * r.purity if pd.notna(r.purity) else math.nan)} | "
              f"{fmt(100 * r.gt_share if pd.notna(r.gt_share) else math.nan)} |")
        w('')
        w('| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |')
        w('|---|---|---|---|---|---|---|')
        for _, r in sub.iterrows():
            w(f"| {r.method_a} - {r.method_b} | {r.mean_pp:+.2f} | [{fmt(r.ci_lo)}, {fmt(r.ci_hi)}] | "
              f"{r.wins}/{r.n} | {fmt(r.wilcoxon_p, 4)} | {r.AA_mean_pp:+.2f} | {r.per_split_pp} |")
        w('')

    # Noise floor of L1 on identical pools; runtimes.
    rf = split_df[split_df.learner == 'RF']
    w('## Learner noise on identical pools\n')
    for e in sorted(rf.experiment.unique()):
        x = rf[rf.experiment == e]['OA_seed_range'] * 100
        w(f"* {e} RF: OA range across learner seeds 0-2 on the same pool: median {x.median():.2f} pp, "
          f"95th percentile {x.quantile(0.95):.2f} pp, max {x.max():.2f} pp ({len(x)} pools). "
          'RBF-SVM is deterministic (0 pp). Paper network: up to 8.28 pp.')
    w('')
    w('## Run times\n')
    uniq = df.drop_duplicates('fit_key')
    for (e, l), g in uniq.groupby(['experiment', 'learner']):
        w(f"* {e} {l}: {len(g)} distinct fits, fit {g.fit_s.sum() / 60:.1f} min + predict "
          f"{g.predict_s.sum() / 60:.1f} min in total; median {g.fit_s.median():.2f} s fit per model.")
    w(f"* {len(df)} result rows from {df.fit_key.nunique()} distinct fits (identical pools reuse one fit).")
    info = sorted((GEN / 'e2_pools').rglob('rho_*_info.json'))
    if info:
        sel = [json.loads(p.read_text(encoding='utf-8')) for p in info]
        w(f"* E2 selection (all rules + budget controls per cell): median "
          f"{np.median([s['selector_s'] for s in sel]):.1f} s, max {max(s['selector_s'] for s in sel):.1f} s.")
    w('')
    if info:
        w('## E2 claim statistics\n')
        w('| suite | dataset | split | rho | K | domain | claimed pixels | claim pairs | multi-claimed | |P| | infeasible controls |')
        w('|---|---|---|---|---|---|---|---|---|---|---|')
        for p in info:
            s = json.loads(p.read_text(encoding='utf-8'))
            parts = p.parts
            rho = p.name.split('_')[1]
            infeas = ', '.join(k.replace('_infeasible', '') for k in s if k.endswith('_infeasible'))
            pp = np.load(p.with_name(f'rho_{rho}_pools.npz'))
            w(f"| {parts[-4]} | {parts[-3]} | {parts[-2].replace('split_', '')} | {rho} | {s['K']} | "
              f"{s['domain_size']} | {s['claimed_pixels']} | {s['claim_pairs']} | "
              f"{s['conflicts']['eligible_multi_claimed_samples']} | "
              f"{len(pp['pre_admission_competitive__ids'])} | {infeas} |")
        w('')
    w('## Limitations\n')
    w('* The CPU learners (RandomForest, RBF-SVM on fixed hand-crafted features) are not the paper\'s '
      '3-stage S2ENet; these results show whether the pool effect transfers to other learners, not what '
      'the paper\'s network does.')
    w('* E2 is one self-training round with an RF generator trained on the few seeds; it is not an '
      'iterative self-training method and its claim threshold 2/K was fixed in advance, not tuned.')
    w('* n = 5 splits per cell: t-intervals use df = 4 and the exact Wilcoxon cannot go below p = 0.0625. '
      'Many cells are tested without multiplicity correction, so isolated significant cells should not '
      'be over-read.')
    w('* Cells, learners, splits and settings are exactly those of the plan; any amendment is listed '
      'in the plan file.')
    w('* Pool purity uses ground truth for description only; raw-data pools contain pixels without '
      'ground truth, so their purity is over the GT-labelled share.')
    REPORT.write_text('\n'.join(L) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
