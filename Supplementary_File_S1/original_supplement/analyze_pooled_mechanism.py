"""Instance-pooled mechanism statistics (each disputed / admitted instance counts once, across the five splits).

Replaces split-averaged accuracies, which give a split with a handful of disputed instances the same weight as a split
with thousands. Also characterizes exactly how the competitive pool differs from the independent pool.
Writes paper_assets/analysis/pooled_mechanism.csv and prints a summary.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np

from analyze_conflicts import class_candidates, topk
from config_epg import get_epg_config
from dataset_epg import load_data
from epg_module import normalize_with_stats
from generate_seeds import load_seeds_from_json

ROOT = Path(__file__).resolve().parent
EXP = ROOT / 'results' / 'experiments'
OUT = ROOT / 'paper_assets' / 'analysis'
SETUP = {
    'MUUFL': ('protocols/MUUFL-Inductive-v1', {(False, 10): 'muufl_inductive_v1_pgpl_baseline', (True, 10): 'muufl_inductive_v1_competitive_epg_topk_010',
                                             (False, 5): 'muufl_inductive_v1_epg_topk_005', (True, 5): 'muufl_inductive_v1_competitive_epg_topk_005'}),
    'Trento': ('protocols/Trento-Inductive-v1', {(False, 10): 'trento_inductive_v1_pgpl_baseline', (True, 10): 'trento_inductive_v1_competitive_epg_topk_010',
                                                (False, 5): 'trento_inductive_v1_epg_topk_005', (True, 5): 'trento_inductive_v1_competitive_epg'}),
}


def main() -> None:
    rows = []
    for ds, (root, names) in SETUP.items():
        manifest = json.loads((ROOT / root / 'protocol.json').read_text(encoding='utf-8'))
        cfg = get_epg_config(ds)
        acc = {k: [] for k in ('last', 'first', 'owner', 'chance', 'claimable')}
        nm = {rho: {'n_pool': 0, 'n_nm': 0, 'final_ok': 0, 'owner_ok': 0} for rho in (10, 5)}
        diff = {rho: {'pool_ind': 0, 'removed': 0, 'removed_ok': 0, 'relabeled': 0, 'relabeled_ind_ok': 0, 'relabeled_comp_ok': 0, 'kept': 0, 'kept_ok': 0}
                for rho in (10, 5)}
        for item in manifest['splits']:
            split = item['split_seed']
            sd = Path(item['directory'])
            os.environ[f'PGPL_{ds.upper()}_SPLIT_DIR'] = str((ROOT / sd).resolve())
            hsi, lidar, _, test, gt = load_data(ds)
            stats = EXP / f"{names[(False, 10)]}_split{split}" / ds / 'normalization_stats.json'
            hsi_n, lidar_n = normalize_with_stats(hsi, lidar, str(stats))
            lidar_n = lidar_n[..., None] if lidar_n.ndim == 2 else lidar_n
            seeds = load_seeds_from_json(str(ROOT / sd / f'seeds_{ds.lower()}.json'))
            gold = np.zeros(gt.shape, bool)
            for pts in seeds.values():
                for r_, c_ in pts:
                    gold[r_, c_] = True
            cands, coords = class_candidates(hsi_n, lidar_n, gt, seeds, gold, test != 0, cfg)
            ids = np.array(sorted(cands))
            n = len(coords)
            truth = gt[coords[:, 0], coords[:, 1]]
            score = np.full((len(ids), n), np.inf)
            for k, cid in enumerate(ids):
                idx, sc = cands[cid]
                score[k, idx] = sc[idx]
            claim = np.isfinite(score)
            multi = np.where(claim.sum(0) > 1)[0]
            owner_all = np.where(claim.any(0), ids[score.argmin(0)], 0)
            for i in multi:
                cl = ids[claim[:, i]]
                acc['last'].append(cl.max() == truth[i])
                acc['first'].append(cl.min() == truth[i])
                acc['owner'].append(owner_all[i] == truth[i])
                acc['chance'].append(float(np.mean(cl == truth[i])))
                acc['claimable'].append(bool(truth[i] in cl))
            for rho in (10, 5):
                final = np.zeros(n, int)
                for cid in ids:
                    a = cands[cid][0]
                    final[a[:topk(len(a), rho / 100)]] = cid
                sel = final > 0
                bad = sel & (owner_all != final)
                nm[rho]['n_pool'] += int(sel.sum())
                nm[rho]['n_nm'] += int(bad.sum())
                nm[rho]['final_ok'] += int((truth[bad] == final[bad]).sum())
                nm[rho]['owner_ok'] += int((truth[bad] == owner_all[bad]).sum())
                a = np.load(EXP / f"{names[(False, rho)]}_split{split}" / ds / 'epg_labels.npy')
                b = np.load(EXP / f"{names[(True, rho)]}_split{split}" / ds / 'epg_labels.npy')
                sa, sb = a > 0, b > 0
                removed = sa & ~sb
                relab = sa & sb & (a != b)
                kept = sa & sb & (a == b)
                d = diff[rho]
                d['pool_ind'] += int(sa.sum())
                d['removed'] += int(removed.sum())
                d['removed_ok'] += int((gt[removed] == a[removed]).sum())
                d['relabeled'] += int(relab.sum())
                d['relabeled_ind_ok'] += int((gt[relab] == a[relab]).sum())
                d['relabeled_comp_ok'] += int((gt[relab] == b[relab]).sum())
                d['kept'] += int(kept.sum())
                d['kept_ok'] += int((gt[kept] == a[kept]).sum())
            print(ds, split, flush=True)
        n_multi = len(acc['last'])
        rows.append({'dataset': ds, 'kind': 'disputed_rules', 'n': n_multi, 'last_writer': np.mean(acc['last']), 'first_writer': np.mean(acc['first']),
                     'random_claimant': np.mean(acc['chance']), 'min_score': np.mean(acc['owner']), 'true_class_among_claimants': np.mean(acc['claimable'])})
        for rho in (10, 5):
            m = nm[rho]
            rows.append({'dataset': ds, 'kind': f'non_minimal_rho{rho}', 'n': m['n_nm'], 'pool': m['n_pool'], 'admitted_label_correct': m['final_ok'] / max(m['n_nm'], 1),
                         'owner_label_correct': m['owner_ok'] / max(m['n_nm'], 1)})
            d = diff[rho]
            rows.append({'dataset': ds, 'kind': f'pool_change_rho{rho}', 'n': d['pool_ind'], 'removed': d['removed'], 'removed_correct': d['removed_ok'] / max(d['removed'], 1),
                         'relabeled': d['relabeled'], 'relabeled_independent_correct': d['relabeled_ind_ok'] / max(d['relabeled'], 1),
                         'relabeled_competitive_correct': d['relabeled_comp_ok'] / max(d['relabeled'], 1), 'kept': d['kept'], 'kept_correct': d['kept_ok'] / max(d['kept'], 1)})
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / 'pooled_mechanism.csv').open('w', newline='', encoding='utf-8') as h:
        w = csv.DictWriter(h, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print({k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})


if __name__ == '__main__':
    main()
