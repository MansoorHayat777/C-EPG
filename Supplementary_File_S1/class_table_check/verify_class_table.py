"""Recompute the class-level accuracy changes of the class-level diagnostics table
(competitive minus independent, rho = 10%, development splits) from the prediction
maps and the labelled test masks in ../original_supplement.

The test masks store the class index of every held-out test pixel (0 elsewhere), so
no other ground-truth file is needed. The script checks that the per-class counts of
each mask equal those in the split's metadata.json and that the overall accuracy
recomputed from each map equals the value in the run's summary.json.
Run:  python verify_class_table.py   (from this folder; needs numpy and scipy)
"""
import json, csv, numpy as np
from pathlib import Path
from scipy.io import loadmat
ROOT = Path(__file__).resolve().parent.parent / 'original_supplement'
SPLITS = [42, 123, 2021, 3407, 9999]
SETS = {'MUUFL': ('muufl_inductive_v1_pgpl_baseline', 'muufl_inductive_v1_competitive_epg_topk_010', 'MUUFL-Inductive-v1',
                  ['Trees', 'Mostly grass', 'Mixed ground surface', 'Dirt and sand', 'Road', 'Water', 'Building shadow',
                   'Building', 'Sidewalk', 'Yellow curb', 'Cloth panels']),
        'Trento': ('trento_inductive_v1_pgpl_baseline', 'trento_inductive_v1_competitive_epg_topk_010', 'Trento-Inductive-v1',
                   ['Apple trees', 'Buildings', 'Ground', 'Wood', 'Vineyard', 'Roads'])}
ref = {(r['dataset'], r['class']): float(r['d_acc'])
       for r in csv.DictReader(open(ROOT / 'paper_assets/analysis/class_matched.csv')) if r['rho_pct'] == '10'}
rows, max_oa = [], 0.0
for ds, (ind, comp, proto, names) in SETS.items():
    vals = {n: [] for n in names}
    for s in SPLITS:
        tm = loadmat(ROOT / 'protocols' / proto / f'split_{s}' / 'test_mask.mat')['test_mask'].astype(int)
        meta = json.load(open(ROOT / 'protocols' / proto / f'split_{s}' / 'metadata.json'))
        for c, v in meta['class_counts'].items():
            assert (tm == int(c)).sum() == v['test'], (ds, s, c)
        pred = {}
        for key, name in (('ind', ind), ('comp', comp)):
            d = ROOT / 'results/experiments' / f'{name}_split{s}' / ds
            pred[key] = np.load(d / 'full_inference_map.npy')
            oa = (pred[key][tm > 0] == tm[tm > 0]).mean()
            max_oa = max(max_oa, abs(oa - json.load(open(d / 'summary.json'))['oa']))
        for cid, n in enumerate(names, 1):
            w = tm == cid
            vals[n].append(((pred['comp'][w] == cid).mean() - (pred['ind'][w] == cid).mean()) * 100)
    for n in names:
        m = float(np.mean(vals[n])); rows.append((ds, n, m, ref[(ds, n)], abs(m - ref[(ds, n)])))
with open(Path(__file__).resolve().parent / 'class_table_independent_check.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['dataset', 'class', 'recomputed_delta_pp', 'class_matched_csv_delta_pp', 'abs_diff']); w.writerows(rows)
print('max |OA(map) - OA(summary.json)| over 20 runs: %.2e' % max_oa)
print('max |recomputed - class_matched.csv| over 17 classes: %.2e' % max(r[4] for r in rows))
