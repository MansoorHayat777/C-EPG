"""R1.1: exact ownership ties on the five MUUFL confirmation splits (main comparison, Tables main and sota).

Same margin computation as cpu_reviewer_analyses.py (tie structure on default costs): for every instance claimed by
two or more classes, the margin between its two lowest claimant costs. Ownership does not depend on rho
(Proposition 1e), so the rho = 0.100 caches cover both budgets.

Input (read-only): study_2027/results/extensions/confirmation/selector_only/MUUFL/split_*/rho_0.100/candidate_scores.npz
Output: electronics_revision/results/ties_confirmation.csv
Usage: python -I electronics_revision/scripts/ties_confirmation.py
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / 'study_2027' / 'results' / 'extensions' / 'confirmation' / 'selector_only' / 'MUUFL'
OUT = ROOT / 'electronics_revision' / 'results' / 'ties_confirmation.csv'
SPLITS = (31415, 27182, 16180, 57721, 86753)


def main() -> None:
    rows = []
    for sp in SPLITS:
        z = np.load(CACHE / f'split_{sp}' / 'rho_0.100' / 'candidate_scores.npz')
        ids, cls, scr = z['candidate_ids'], z['candidate_class_ids'], z['reliability_scores']
        by_id = defaultdict(list)
        for i, k, s in zip(ids.tolist(), cls.tolist(), scr.tolist()):
            by_id[i].append((s, k))
        margins, exact = [], 0
        for claims in by_id.values():
            if len(claims) > 1:
                claims.sort()
                margins.append(claims[1][0] - claims[0][0])
                exact += claims[1][0] == claims[0][0]
        margins = np.asarray(margins)
        rows.append(dict(dataset='MUUFL', split=sp, protocol='confirmation', eligible_pairs=len(ids),
                         claimed_instances=len(by_id), contested_instances=len(margins), exact_ties=exact,
                         min_margin=float(margins.min()), margin_median=float(np.median(margins))))
    with OUT.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    print('total contested', sum(r['contested_instances'] for r in rows), 'exact ties', sum(r['exact_ties'] for r in rows),
          'smallest margin', min(r['min_margin'] for r in rows))
    print('wrote', OUT)


if __name__ == '__main__':
    main()
