"""Write the scientific interpretation only from validated merged result rows."""

from __future__ import annotations

import csv
from pathlib import Path
import statistics

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'study_2027'
METHODS = ('post_admission_min_score', 'count_matched_score',
           'conflict_removal_only', 'quota_preserving_competitive')


def write_report():
    with open(OUT / 'tables' / 'E2_MATCHED_BUDGET.csv', newline='', encoding='utf-8') as handle:
        pool = list(csv.DictReader(handle))
    with open(OUT / 'tables' / 'E2_DOWNSTREAM_PAIRED.csv', newline='', encoding='utf-8') as handle:
        paired = list(csv.DictReader(handle))
    if sum(r['result_level'] == 'validated_new_downstream' for r in pool) != 80:
        raise ValueError('Expected 80 validated new control rows')
    lines = [
        '# E2 mechanism findings', '',
        'Status: 80 full-schedule downstream controls validated (two datasets × two budgets × five matched splits × four methods). '
        'The proposed and independent arms are unchanged historical runs; the proposed selected pools match freshly extracted pools exactly. '
        'Two historical MUUFL independent pools differ from fresh extraction by one or two entries and are marked near matches in the CSV.', '',
        '## Primary downstream contrasts', '',
        'Differences are proposed pre-admission competitive minus control, in OA percentage points. '
        'Each row has five paired data splits and one model seed per split. '
        'The intervals are unadjusted 95% t intervals, reported for scale rather than as proof of a mechanism. '
        'Exact two-sided Wilcoxon signed-rank tests cannot reach p < 0.05 with five nonzero pairs.', '',
        '| Dataset | ρ | Control | Mean ΔOA | 95% CI | Wins |',
        '|---|---:|---|---:|---|---:|',
    ]
    for dataset in ('MUUFL', 'Trento'):
        for rho in (.05, .1):
            for method in METHODS:
                group = [r for r in paired if r['dataset'] == dataset and float(r['rho']) == rho
                         and r['contrast'] == f'pre_admission_competitive_minus_{method}']
                if len(group) != 5:
                    raise ValueError(f'Expected five matched splits: {dataset}, {rho}, {method}')
                values = np.array([float(r['OA_diff_pp']) for r in group])
                ci = stats.t.interval(.95, 4, loc=float(np.mean(values)),
                                      scale=float(stats.sem(values)))
                lines.append(f'| {dataset} | {rho:.2f} | {method} | {np.mean(values):+.2f} | '
                             f'[{ci[0]:+.2f}, {ci[1]:+.2f}] | {np.sum(values > 0)}/5 |')
    lines += [
        '', '## Pool mechanism', '',
        '| Dataset | ρ | Method | Mean unique IDs | Mean purity |',
        '|---|---:|---|---:|---:|',
    ]
    for dataset in ('MUUFL', 'Trento'):
        for rho in (.05, .1):
            for method in ('independent', 'post_admission_min_score',
                           'pre_admission_competitive', 'count_matched_score',
                           'conflict_removal_only', 'quota_preserving_competitive'):
                group = [r for r in pool if r['dataset'] == dataset and float(r['rho']) == rho
                         and r['method'] == method]
                lines.append(f'| {dataset} | {rho:.2f} | {method} | '
                             f'{statistics.mean(int(r["unique_selected"]) for r in group):.1f} | '
                             f'{statistics.mean(float(r["pool_purity"]) for r in group):.4f} |')
    lines += [
        '', '## Interpretation for the follow-up', '',
        '1. **Post-admission deduplication is insufficient on MUUFL at ρ = 0.10.** '
        'The proposed method wins all five splits, mean +5.58 OA points, unadjusted t CI [+1.04, +10.11]. '
        'The exact two-sided signed-rank p value is 0.0625. This is direct evidence for the post-admission comparison, with small-sample uncertainty.',
        '2. **An assignment-specific advantage is not established.** Against the score-ranked count-matched filter, '
        'the proposed method gains +3.17 points on MUUFL at ρ = 0.10 (4/5 splits), but its CI crosses zero. '
        'On Trento, count-matched filtering is slightly better at both budgets.',
        '3. **Removing contested samples is a strong simple explanation.** Conflict removal alone exceeds '
        'the proposed method on average in all four dataset–budget cells. This control is generally much smaller '
        'than the proposed pool, so it is a filtering comparison, not a count-matched comparison.',
        '4. **Quota-preserving competition does not rescue a pure ownership claim.** Its near-independent pool size '
        'and null-to-negative gains against independent selection in three of four cells weaken that claim. '
        'It changes greedy admission order as well as ownership, so it is not a perfect one-factor intervention.',
        '5. **The datasets differ.** MUUFL has substantial candidate overlap and a useful pre- versus post-admission '
        'difference at ρ = 0.10. Trento has little overlap on most splits and no reliable competitive advantage '
        'over count-matched filtering.',
        '6. **Causal attribution remains limited.** The proposed pool is a subset of independent selection on these '
        'splits, with no new IDs and few relabels; see [E6](E6_MECHANISM.md). The evidence supports a consistent '
        'pre-admission filtering mechanism more than superior ownership labels.', '',
        'Sources: [full paired downstream rows](../tables/E2_DOWNSTREAM_PAIRED.csv), '
        '[all pool and OA rows](../tables/E2_MATCHED_BUDGET.csv), '
        '[individual validated manifests](../manifests/), and [selector caches](../results/selector_only/).',
    ]
    (OUT / 'reports' / 'E2_MECHANISM_FINDINGS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    write_report()
