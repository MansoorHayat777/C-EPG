"""Label-blind class-budget controls for the class-distribution confound.

Every control starts from the same pool as post_admission_min_score (per-class
top-rho admission, overlaps resolved by minimum cost) and truncates each class
k to a budget B_k by the class's own cost ranking. Only B_k differs:

  budget_proportional : B_k proportional to the class's count in that pool
                        (original class mix, shrunk to the proposed total)
  budget_uniform      : equal B_k for every class with candidates
  budget_uncontested  : B_k proportional to the class's candidates that no
                        other class claims (conflict-aware, no per-pixel argmin)

All budgets use only candidate claims and costs (no ground-truth labels) and
sum to T = |pre_admission_competitive pool| (pool size matched), subject to the
cap B_k <= pool count of class k; any shortfall is recorded. The existing
class_count_matched_independent control uses the proposed method's own counts.

Downstream runs use main_epg's class_count_matched_independent selector with
the budget file below (no training-code change). Outputs per cache folder:
  budget_<rule>_counts.npz                  (selected_labels = repeated class ids)
  budget_<rule>_independent_selection.npz   (expected pool, for run validation)
Table: study_2027/tables/extensions/BUDGET_CONTROLS_SELECTOR_ONLY.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from study_2027.selectors import select_pseudolabels  # noqa: E402

OUT = ROOT / 'study_2027'
RULES = ('budget_proportional', 'budget_uniform', 'budget_uncontested')


def cache_dir(dataset, split, rho, suite):
    base = OUT / 'results' / 'selector_only' if suite == 'original' else (
        OUT / 'results' / 'extensions' / suite / 'selector_only')
    return base / dataset / f'split_{split}' / f'rho_{rho:.3f}'


def allocate(weights, caps, total):
    """Integer B with sum(B) = min(total, sum caps over positive weights),
    B_k <= caps_k, proportional to weights by water-filling; deterministic
    largest-remainder rounding with ties broken by class order."""
    weights = np.asarray(weights, dtype=float)
    caps = np.asarray(caps, dtype=np.int64)
    usable = (weights > 0) & (caps > 0)
    target = int(min(total, caps[usable].sum()))
    if target == 0:
        return np.zeros(len(caps), dtype=np.int64)
    lo, hi = 0.0, float(caps.max()) / weights[usable].min() + 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if np.minimum(caps, mid * weights)[usable].sum() < target:
            lo = mid
        else:
            hi = mid
    x = np.where(usable, np.minimum(caps, hi * weights), 0.0)
    b = np.minimum(np.floor(x).astype(np.int64), caps)
    short = target - int(b.sum())
    if short > 0:
        order = sorted((k for k in range(len(b)) if usable[k] and b[k] < caps[k]),
                       key=lambda k: (-(x[k] - np.floor(x[k])), k))
        for k in order[:short]:
            b[k] += 1
    while int(b.sum()) > target:  # numerical safety; never expected
        k = int(np.argmax(b))
        b[k] -= 1
    return b


def build(dataset, split, rho, suite, gt=None):
    folder = cache_dir(dataset, split, rho, suite)
    cache = np.load(folder / 'candidate_scores.npz')
    ids = cache['candidate_ids']
    classes = cache['candidate_class_ids']
    scores = cache['reliability_scores'].astype(np.float64)
    budgets = {int(c): rho for c in cache['class_ids']}
    args = (ids, classes, scores, np.ones(len(ids), dtype=bool), budgets)
    proposed = np.load(folder / 'pre_admission_competitive_selection.npz')
    total = len(proposed['selected_ids'])
    post = select_pseudolabels(*args, 'post_admission_min_score')
    class_ids = sorted(budgets)
    caps = np.array([post['class_counts'].get(c, 0) for c in class_ids])
    claims = {}
    for sample, label in zip(ids.tolist(), classes.tolist()):
        claims.setdefault(sample, set()).add(int(label))
    uncontested = np.array([sum(1 for s, cl in claims.items() if cl == {c}) for c in class_ids])
    weights = {'budget_proportional': caps,
               'budget_uniform': (caps > 0).astype(float),
               'budget_uncontested': uncontested}
    rows = []
    for rule in RULES:
        b = allocate(weights[rule], caps, total)
        target = {c: int(v) for c, v in zip(class_ids, b)}
        out = select_pseudolabels(*args, 'class_count_matched_independent',
                                  config={'target_class_counts': target})
        counts_path = folder / f'{rule}_counts.npz'
        sel_path = folder / f'{rule}_independent_selection.npz'
        labels_rep = np.repeat(np.array(class_ids, dtype=np.int64), b)
        for path, payload in ((counts_path, {'selected_labels': labels_rep}),
                              (sel_path, {'selected_ids': out['selected_ids'],
                                          'selected_labels': out['selected_labels'],
                                          'selected_scores': out['selected_scores']})):
            if path.exists():
                prior = np.load(path)
                if not all(np.array_equal(prior[k], v) for k, v in payload.items()):
                    raise AssertionError(f'Existing budget control changed: {path}')
            else:
                np.savez_compressed(path, **payload)
        # main_epg rebuilds counts with np.unique over selected_labels: check equivalence.
        rebuilt = {int(c): int(np.sum(labels_rep == c)) for c in np.unique(labels_rep)}
        check = select_pseudolabels(*args, 'class_count_matched_independent',
                                    config={'target_class_counts': rebuilt})
        if not np.array_equal(check['selected_ids'], out['selected_ids']):
            raise AssertionError(f'Counts file does not reproduce selection: {counts_path}')
        overlap = len(np.intersect1d(out['selected_ids'], proposed['selected_ids']))
        purity = ''
        if gt is not None and len(out['selected_ids']):
            purity = float(np.mean(gt.ravel()[out['selected_ids']] == out['selected_labels']))
        rows.append({'suite': suite, 'dataset': dataset, 'split': split, 'rho': rho,
                     'control': f'{rule}_independent', 'target_total': total,
                     'selected': len(out['selected_ids']),
                     'shortfall': total - len(out['selected_ids']),
                     'overlap_with_proposed': overlap, 'pool_purity': purity,
                     'budget_json': json.dumps(target),
                     'proposed_counts_json': json.dumps(
                         {int(c): int(np.sum(proposed['selected_labels'] == c)) for c in class_ids}),
                     'uncontested_json': json.dumps(dict(zip(class_ids, uncontested.tolist())))})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', default='MUUFL,Trento')
    parser.add_argument('--splits', default='42,123,2021,3407,9999')
    parser.add_argument('--rho', default='0.05,0.10')
    parser.add_argument('--suite', choices=('original', 'raw_data', 'confirmation'), default='original')
    args = parser.parse_args()
    rows = []
    for dataset in args.datasets.split(','):
        gt = None
        if args.suite != 'raw_data':
            import scipy.io as sio
            gt_file = {'MUUFL': 'MUUFL/gt.mat', 'Trento': 'Trento/gt.mat',
                       'Houston': 'Houston2013/gt.mat'}[dataset]
            gt = np.asarray(sio.loadmat(ROOT / 'data' / gt_file)['gt'], dtype=np.int64)
            gt[gt < 0] = 0
        for rho in [float(x) for x in args.rho.split(',')]:
            for split in [int(x) for x in args.splits.split(',')]:
                rows.extend(build(dataset, split, rho, args.suite, gt))
    table = OUT / 'tables' / 'extensions' / f'BUDGET_CONTROLS_SELECTOR_ONLY_{args.suite}.csv'
    table.parent.mkdir(parents=True, exist_ok=True)
    with open(table, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {len(rows)} rows to {table.relative_to(ROOT)}')
    for r in rows:
        print(f"{r['dataset']} s{r['split']} rho{r['rho']} {r['control']}: "
              f"{r['selected']}/{r['target_total']} (shortfall {r['shortfall']}), "
              f"overlap {r['overlap_with_proposed']}, purity {r['pool_purity'] if r['pool_purity']=='' else round(r['pool_purity'],3)}")


if __name__ == '__main__':
    main()
