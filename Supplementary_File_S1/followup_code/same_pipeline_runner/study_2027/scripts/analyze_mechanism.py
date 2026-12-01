"""Pair-level and sample-level diagnostics from immutable candidate caches."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'study_2027'
sys.path.insert(0, str(ROOT))
from dataset_epg import load_data  # noqa: E402


def rows_for(dataset, split, rho, gt):
    folder = OUT / 'results' / 'selector_only' / dataset / f'split_{split}' / f'rho_{rho:.3f}'
    cache = np.load(folder / 'candidate_scores.npz')
    ids, classes, scores = (cache[k] for k in
                            ('candidate_ids', 'candidate_class_ids', 'reliability_scores'))
    by_id = {}
    for sample, label, score in zip(ids, classes, scores):
        by_id.setdefault(int(sample), []).append((int(label), float(score)))
    contested = {i: sorted(pairs, key=lambda p: (p[1], p[0]))
                 for i, pairs in by_id.items() if len(pairs) > 1}
    owner_correct = np.mean([pairs[0][0] == gt.ravel()[i] for i, pairs in contested.items()]) if contested else np.nan
    margins = [pairs[1][1] - pairs[0][1] for pairs in contested.values()]
    independent = np.load(folder / 'independent_selection.npz')
    base = dict(zip(independent['selected_ids'].tolist(), independent['selected_labels'].tolist()))
    base_ids = set(base)
    result = []
    for selected_path in sorted(folder.glob('*_selection.npz')):
        method = selected_path.name.removesuffix('_selection.npz')
        current = np.load(selected_path)
        cur = dict(zip(current['selected_ids'].tolist(), current['selected_labels'].tolist()))
        cur_ids = set(cur)
        retained = base_ids & cur_ids
        removed = base_ids - cur_ids
        new = cur_ids - base_ids
        correct = sum(gt.ravel()[i] == label for i, label in cur.items())
        per_class = {}
        for c in sorted(set(classes.tolist())):
            class_ids = [i for i, label in cur.items() if label == c]
            per_class[int(c)] = {
                'selected': len(class_ids),
                'precision': float(np.mean([gt.ravel()[i] == c for i in class_ids])) if class_ids else None,
                'coverage_of_gt_class': len(class_ids) / max(1, int(np.sum(gt == c))),
            }
        multiplicity = {m: sum(len(p) == m for p in by_id.values())
                        for m in sorted(set(len(p) for p in by_id.values()))}
        result.append({
            'dataset': dataset, 'split_seed': split, 'rho': rho, 'method': method,
            'eligible_pairs': len(ids), 'eligible_unique_samples': len(by_id),
            'multi_claimed_unique_samples': len(contested),
            'competing_pairs_on_multi_claimed': sum(len(p) for p in contested.values()),
            'multiplicity_json': json.dumps(multiplicity, sort_keys=True),
            'admitted_pairs_before_dedup': sum(int(np.ceil(rho * np.sum(classes == c)))
                                               for c in set(classes.tolist())),
            'selected_unique_samples': len(cur),
            'removed_unique_vs_independent': len(removed),
            'newly_admitted_unique_vs_independent': len(new),
            'relabeled_retained_vs_independent': sum(cur[i] != base[i] for i in retained),
            'correct_selected': correct,
            'pool_purity': correct / len(cur) if cur else '',
            'retained_purity_vs_base': (sum(gt.ravel()[i] == base[i] for i in retained) / len(retained)
                                        if retained else ''),
            'removed_purity_vs_base': (sum(gt.ravel()[i] == base[i] for i in removed) / len(removed)
                                       if removed else ''),
            'contested_owner_correctness': owner_correct,
            'contested_cost_margin_median': float(np.median(margins)) if margins else '',
            'per_class_json': json.dumps(per_class, sort_keys=True),
            'result_level': 'selector_only',
        })
    return result


def main():
    rows = []
    for dataset in ('MUUFL', 'Trento'):
        _, _, _, _, gt = load_data(dataset)
        for rho in (.05, .1):
            for split in (42, 123, 2021, 3407, 9999):
                rows.extend(rows_for(dataset, split, rho, gt))
    path = OUT / 'tables' / 'E6_MECHANISM.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {len(rows)} mechanism rows to {path}')


if __name__ == '__main__':
    main()
