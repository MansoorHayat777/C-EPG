"""Initial pools of the admission rules and budget controls (pool size, purity, empty classes, max/min class count).

Reads the cached selections study_2027/results/selector_only/<DS>/split_<s>/rho_<rho>/<rule>_selection.npz
(selected_ids = row * W + col, selected_labels) of the five development splits and scores them against the
ground-truth map. Writes electronics_revision/results/budget_controls_pools.csv (means over splits); used for the
pool-quality and class-coverage statements on the budget controls (Section 4.4, 'Practical advantages').
"""
from __future__ import annotations

import contextlib
import csv
import io
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dataset_epg import load_data  # noqa: E402

CACHE = ROOT / 'study_2027' / 'results' / 'selector_only'
OUT = ROOT / 'electronics_revision' / 'results' / 'budget_controls_pools.csv'
SPLITS = (42, 123, 2021, 3407, 9999)
RULES = ['independent', 'post_admission_min_score', 'pre_admission_competitive', 'class_count_matched_independent',
         'budget_proportional_independent', 'budget_uniform_independent', 'budget_uncontested_independent',
         'conflict_removal_only']
K = {'MUUFL': 11, 'Trento': 6}


def gt_map(ds, split):
    os.environ[f'PGPL_{ds.upper()}_SPLIT_DIR'] = str(ROOT / 'protocols' / f'{ds}-Inductive-v1' / f'split_{split}')
    with contextlib.redirect_stdout(io.StringIO()):
        *_, gt = load_data(ds)
    return np.asarray(gt)


def main():
    rows = []
    for ds in ('MUUFL', 'Trento'):
        for rho in ('0.050', '0.100'):
            for rule in RULES:
                vals = []
                for s in SPLITS:
                    gt = gt_map(ds, s)
                    z = np.load(CACHE / ds / f'split_{s}' / f'rho_{rho}' / f'{rule}_selection.npz')
                    ids, lab = z['selected_ids'], z['selected_labels']
                    true = gt.reshape(-1)[ids]
                    counts = np.array([np.sum(lab == k) for k in range(1, K[ds] + 1)])
                    nz = counts[counts > 0]
                    vals.append((len(ids), 100 * np.mean(lab == true), int(np.sum(counts == 0)), nz.max() / nz.min()))
                v = np.array(vals, float)
                rows.append(dict(dataset=ds, rho=rho, rule=rule, n_splits=len(SPLITS), pool=v[:, 0].mean(),
                                 purity=v[:, 1].mean(), empty_classes=v[:, 2].mean(), max_min=v[:, 3].mean()))
    with open(OUT, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
