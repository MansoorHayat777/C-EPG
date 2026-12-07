"""R1.5: correlation between initial-pool purity gain and test OA gain (full PGPL runs).

Source: study_2027/tables/E2_MATCHED_BUDGET.csv (selector-only purity joined with the
archived downstream OA of each rule; MUUFL and Trento development splits, rho 5% and 10%,
model seed 2026). Gains are taken relative to independent selection on the same split and rho.
Rows are tagged by pipeline (historical paper runs vs the follow-up runner) because identical
Trento pools differ by up to 18.89 pp OA between the two (study_2027/reports/SAME_PIPELINE.md).
Read-only; writes electronics_revision/results/purity_oa_*.csv|json.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'study_2027' / 'tables' / 'E2_MATCHED_BUDGET.csv'
OUT = ROOT / 'electronics_revision' / 'results'


def corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 4:
        return {'n': len(x)}
    pr, pp = stats.pearsonr(x, y)
    sr, sp = stats.spearmanr(x, y)
    # 95% CI for Pearson r via Fisher z
    z, se = math.atanh(pr), 1 / math.sqrt(len(x) - 3)
    lo, hi = math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se)
    slope = np.polyfit(x, y, 1)[0]
    return {'n': len(x), 'pearson_r': pr, 'pearson_ci95': [lo, hi], 'pearson_p': pp,
            'spearman_rho': sr, 'spearman_p': sp, 'slope_pp_OA_per_pp_purity': slope,
            'sign_agreement': float(np.mean(np.sign(x) == np.sign(y)))}


def main():
    rows = [r for r in csv.DictReader(open(SRC, encoding='utf-8')) if r['OA'] and r['pool_purity']]
    for r in rows:
        r['pipeline'] = 'historical' if r['result_file'].startswith('results/') else 'runner'
    base = {(r['dataset'], r['rho'], r['split_seed']): r for r in rows if r['method'] == 'independent'}
    pairs = []
    for r in rows:
        if r['method'] == 'independent':
            continue
        b = base[(r['dataset'], r['rho'], r['split_seed'])]
        pairs.append({'dataset': r['dataset'], 'rho': r['rho'], 'split': r['split_seed'],
                      'rule': r['method'], 'pipeline_rule': r['pipeline'], 'pipeline_base': b['pipeline'],
                      'pool_size': int(r['unique_selected']), 'pool_size_indep': int(b['unique_selected']),
                      'purity': 100 * float(r['pool_purity']), 'purity_indep': 100 * float(b['pool_purity']),
                      'OA': 100 * float(r['OA']), 'OA_indep': 100 * float(b['OA']),
                      'd_purity': 100 * (float(r['pool_purity']) - float(b['pool_purity'])),
                      'd_OA': 100 * (float(r['OA']) - float(b['OA']))})
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'purity_oa_pairs.csv', 'w', newline='', encoding='utf-8') as h:
        w = csv.DictWriter(h, fieldnames=pairs[0].keys()); w.writeheader(); w.writerows(pairs)

    def sub(f):
        s = [p for p in pairs if f(p)]
        return corr([p['d_purity'] for p in s], [p['d_OA'] for p in s])

    same = lambda p: p['pipeline_rule'] == p['pipeline_base']
    res = {
        'all_rules_all_cells': sub(lambda p: True),
        'all_rules_same_pipeline': sub(same),
        'MUUFL_all_rules': sub(lambda p: p['dataset'] == 'MUUFL'),
        'Trento_all_rules': sub(lambda p: p['dataset'] == 'Trento'),
        'Trento_same_pipeline': sub(lambda p: p['dataset'] == 'Trento' and same(p)),
        'competitive_only_both_datasets': sub(lambda p: p['rule'] == 'pre_admission_competitive'),
        'competitive_only_MUUFL': sub(lambda p: p['rule'] == 'pre_admission_competitive' and p['dataset'] == 'MUUFL'),
        'competitive_only_Trento': sub(lambda p: p['rule'] == 'pre_admission_competitive' and p['dataset'] == 'Trento'),
        'without_strict_removal': sub(lambda p: p['rule'] != 'conflict_removal_only'),
    }
    # levels: purity vs OA over every pool (including independent)
    lv = [(100 * float(r['pool_purity']), 100 * float(r['OA'])) for r in rows]
    res['levels_all_pools'] = corr(*zip(*lv))
    # partial check: does pool size explain the strict-removal outliers?
    rules = sorted({p['rule'] for p in pairs})
    res['per_rule_mean'] = {
        ru: {'n': sum(p['rule'] == ru for p in pairs),
             'mean_d_purity': float(np.mean([p['d_purity'] for p in pairs if p['rule'] == ru])),
             'mean_d_OA': float(np.mean([p['d_OA'] for p in pairs if p['rule'] == ru])),
             'mean_pool_ratio': float(np.mean([p['pool_size'] / p['pool_size_indep'] for p in pairs if p['rule'] == ru]))}
        for ru in rules}
    (OUT / 'purity_oa_correlation.json').write_text(json.dumps(res, indent=2), encoding='utf-8')
    for k, v in res.items():
        if k == 'per_rule_mean':
            for ru, d in v.items():
                print(f'  {ru:34s} n={d["n"]:2d} dPur={d["mean_d_purity"]:+6.2f} dOA={d["mean_d_OA"]:+6.2f} size={d["mean_pool_ratio"]:.2f}')
        else:
            print(f'{k:34s} n={v["n"]:3d} r={v.get("pearson_r", float("nan")):+.2f} '
                  f'CI=[{v["pearson_ci95"][0]:+.2f},{v["pearson_ci95"][1]:+.2f}] '
                  f'rho={v.get("spearman_rho", float("nan")):+.2f} p={v.get("spearman_p", float("nan")):.3f} '
                  f'slope={v.get("slope_pp_OA_per_pp_purity", float("nan")):+.2f} sign={v.get("sign_agreement", float("nan")):.2f}')


if __name__ == '__main__':
    main()
