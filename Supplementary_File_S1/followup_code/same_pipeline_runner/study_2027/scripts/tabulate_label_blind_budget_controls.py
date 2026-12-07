"""Tabulate the downstream runs of the class-budget controls in the extension suites.

analyze_extension_downstream.py tabulates proposed, post-admission, independent and
class-count-matched runs of the extension suites, but not the three size-matched
class-budget controls (budget_{uncontested,proportional,uniform}_independent). This
script fills that gap without modifying it: it imports that module read-only and reuses
its SUITES, load_run (VALIDATED manifests only) and paired (t-interval, exact Wilcoxon).

Outputs (new files only; nothing else is written):
  study_2027/results/generality/label_blind_budget_downstream/BUDGET_RUNS.csv
      one row per VALIDATED budget-control run (OA/AA/kappa in percent)
  study_2027/results/generality/label_blind_budget_downstream/BUDGET_PAIRED.csv
      paired-by-split contrasts a - b in percentage points:
        proposed (pre_admission_competitive) - each budget control
        each budget control - post_admission_min_score
      with n, mean, wins, 95% t-interval, exact Wilcoxon p and per-split values (JSON).
A contrast is written with however many splits have both runs; readers must require
n = 5 before treating it as an estimate. Uses no GPU; run with CUDA_VISIBLE_DEVICES="".
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True  # importing project modules must not write __pycache__
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')

import csv  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import analyze_extension_downstream as aed  # noqa: E402  (read-only use of its loaders)

sys.path.pop(0)

PRE, POST = aed.PRE, aed.POST
BUDGETS = ('budget_uncontested_independent', 'budget_proportional_independent',
           'budget_uniform_independent')
DEST = aed.OUT / 'results' / 'generality' / 'label_blind_budget_downstream'
# The class-budget controls exist only for the label-blind (_raw) and confirmation (_conf)
# candidate suites; the other extension suites have no budget-control manifests.
SUITE_SUFFIXES = ('_raw', '_conf')


def main():
    run_rows, paired_rows, status = [], [], []
    for key, title, dataset, rho_tag, splits, suffix, _methods, _table in aed.SUITES:
        if suffix not in SUITE_SUFFIXES:
            continue
        runs = {(s, m): aed.load_run(dataset, rho_tag, s, m, suffix)
                for s in splits for m in (PRE, POST) + BUDGETS}
        for m in BUDGETS:
            done = [s for s in splits if runs[(s, m)] is not None]
            found = sum((aed.OUT / 'manifests' /
                         f'{dataset.lower()}_s{s}_r{rho_tag}_{m}{suffix}.json').exists()
                        for s in splits)
            status.append(f'{key:16s} {m:34s} manifests {found}/{len(splits)}, '
                          f'validated {len(done)}/{len(splits)}')
            for s in done:
                r = runs[(s, m)]
                run_rows.append({'suite': key, 'dataset': dataset, 'rho_tag': rho_tag, 'split': s,
                                 'method': m, 'tag': r['tag'],
                                 **{k: round(100 * r[k], 4) for k in aed.METRICS},
                                 'wall_minutes': round(r['minutes'], 2)})
            for a, b in ((PRE, m), (m, POST)):
                for metric in ('oa', 'aa'):
                    pairs = [(s, 100 * (runs[(s, a)][metric] - runs[(s, b)][metric]))
                             for s in splits if runs[(s, a)] and runs[(s, b)]]
                    if not pairs:
                        continue
                    res = aed.paired([d for _, d in pairs])
                    paired_rows.append({'suite': key, 'dataset': dataset, 'rho_tag': rho_tag,
                                        'a': a, 'b': b, 'metric': metric, **res,
                                        'per_split': json.dumps({str(s): d for s, d in pairs})})
    DEST.mkdir(parents=True, exist_ok=True)
    for name, rows in (('BUDGET_RUNS.csv', run_rows), ('BUDGET_PAIRED.csv', paired_rows)):
        if not rows:
            print(f'no rows for {name}; nothing written')
            continue
        with open(DEST / name, 'w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f'wrote {(DEST / name).relative_to(aed.ROOT)} ({len(rows)} rows)')
    print('\n'.join(status))
    for r in paired_rows:
        if r['metric'] == 'oa':
            print(f"  {r['suite']:16s} {r['a']} - {r['b']}: n={r['n']} mean {r['mean']:+.2f} "
                  f"[{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] wins {r['wins']}/{r['n']}")


if __name__ == '__main__':
    main()
