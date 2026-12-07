"""Quantify cross-class admission conflicts and pseudo-label purity of the EPG seed pool.

Re-runs only the (training-free) gate/score/selection logic of ``epg_module`` for every
split of a protocol, under three admission rules, and reports conflict frequency and
label purity against the ground truth of the label-hidden support domain (diagnostic only).
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np

from config_epg import get_epg_config
from dataset_epg import load_data
from epg_module import build_epg_unit_vectors, compute_sam_matrix, normalize_with_stats
from generate_seeds import load_seeds_from_json

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'paper_assets' / 'analysis'
PROTOCOLS = {
    'MUUFL': ('protocols/MUUFL-Inductive-v1', 'muufl_inductive_v1_pgpl_baseline'),
    'Trento': ('protocols/Trento-Inductive-v1', 'trento_inductive_v1_pgpl_baseline'),
}


def class_candidates(hsi, lidar, gt, seeds, gold, test, cfg):
    valid = gt != 0
    x_unit, coords = build_epg_unit_vectors(hsi, valid)
    h_all = lidar[valid].reshape(-1, lidar.shape[-1])
    h_range = max(float(np.linalg.norm(h_all.max(0) - h_all.min(0))), 1e-6)
    eligible = valid & ~gold & ~test
    out = {}
    for key, seed_coords in seeds.items():
        if len(seed_coords) == 0:
            continue
        cid = int(key.split('_')[1])
        sc = np.array(seed_coords)
        s_unit = hsi[sc[:, 0], sc[:, 1]]
        s_unit = s_unit / np.maximum(np.linalg.norm(s_unit, axis=1, keepdims=True), 1e-12)
        h_seed = lidar[sc[:, 0], sc[:, 1]].reshape(len(sc), -1)
        sam = compute_sam_matrix(x_unit, s_unit).min(1)
        dh = np.linalg.norm(h_all[:, None, :] - h_seed[None], axis=2).min(1)
        passed = (sam < cfg['T_sam']) & (dh < cfg['T_h']) & eligible[coords[:, 0], coords[:, 1]]
        score = sam / (np.pi / 2) + cfg['lambda_epg'] * dh / h_range
        idx = np.where(passed)[0]
        out[cid] = (idx[np.argsort(score[idx])], score)
    return out, coords


def topk(n, ratio):
    return max(1, min(n, int(np.ceil(n * ratio))))


def simulate(cands, coords, gt, ratio, mode, order=None):
    n = len(coords)
    label = np.zeros(n, dtype=int)
    if mode == 'independent':
        for cid in (order if order is not None else sorted(cands)):
            order, _ = cands[cid]
            if len(order):
                label[order[:topk(len(order), ratio)]] = cid
    else:
        best = np.full(n, np.inf)
        owner = np.zeros(n, dtype=int)
        for cid in sorted(cands):
            order, score = cands[cid]
            better = score[order] < best[order]
            best[order[better]] = score[order][better]
            owner[order[better]] = cid
        for cid in sorted(cands):
            mine = np.where(owner == cid)[0]
            if len(mine):
                label[mine[np.argsort(best[mine])][:topk(len(mine), ratio)]] = cid
    truth = gt[coords[:, 0], coords[:, 1]]
    sel = label > 0
    nonmin = nm_label_acc = nm_owner_acc = float('nan')
    if mode == 'independent':
        best = np.full(n, np.inf)
        owner = np.zeros(n, dtype=int)
        for cid in sorted(cands):
            idx, score = cands[cid]
            better = score[idx] < best[idx]
            best[idx[better]] = score[idx][better]
            owner[idx[better]] = cid
        nonmin = float((owner[sel] != label[sel]).mean()) if sel.any() else float('nan')
        nm = sel & (owner != label)
        nm_label_acc = float((label[nm] == truth[nm]).mean()) if nm.any() else float('nan')
        nm_owner_acc = float((owner[nm] == truth[nm]).mean()) if nm.any() else float('nan')
    per_class = np.array([(label == c).sum() for c in sorted(cands)])
    return {
        'selected': int(sel.sum()),
        'non_minimal_admission': nonmin, 'nonmin_label_acc': nm_label_acc, 'nonmin_owner_acc': nm_owner_acc,
        'purity': float((label[sel] == truth[sel]).mean()) if sel.any() else float('nan'),
        'min_class_count': int(per_class.min()),
        'empty_classes': int((per_class == 0).sum()),
    }


def contested_accuracy(cands, coords, gt):
    """Accuracy of alternative resolution rules on pixels that pass the gate for >= 2 classes."""
    n = len(coords)
    truth = gt[coords[:, 0], coords[:, 1]]
    ids = sorted(cands)
    score = np.full((len(ids), n), np.inf)
    for k, cid in enumerate(ids):
        order, sc = cands[cid]
        score[k, order] = sc[order]
    claim = np.isfinite(score)
    contested = np.where(claim.sum(0) > 1)[0]
    if len(contested) == 0:
        return None
    id_arr = np.array(ids)
    argmin = id_arr[score[:, contested].argmin(0)]
    last = np.array([id_arr[np.where(claim[:, i])[0].max()] for i in contested])
    first = np.array([id_arr[np.where(claim[:, i])[0].min()] for i in contested])
    chance = np.array([(id_arr[claim[:, i]] == truth[i]).mean() for i in contested])
    t = truth[contested]
    return {'contested_pixels': len(contested), 'acc_min_score': float((argmin == t).mean()),
            'acc_last_class': float((last == t).mean()), 'acc_first_class': float((first == t).mean()),
            'acc_random_claimant': float(chance.mean()), 'claimable_by_truth': float(np.mean([claim[ids.index(int(x)) , i] if int(x) in ids else False for x, i in zip(t, contested)]))}


def main() -> None:
    import sys
    selected = sys.argv[1:] or ['MUUFL', 'Trento']
    suffix = '' if selected == ['MUUFL', 'Trento'] else '_' + '_'.join(x.lower() for x in selected)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    contested_rows = []
    order_rows = []
    rng = np.random.default_rng(0)
    for dataset, (root, ref) in ((k, v) for k, v in PROTOCOLS.items() if k in selected):
        manifest = json.loads((ROOT / root / 'protocol.json').read_text(encoding='utf-8'))
        cfg = get_epg_config(dataset)
        for item in manifest['splits']:
            split = item['split_seed']
            split_dir = Path(item['directory'])
            os.environ[f'PGPL_{dataset.upper()}_SPLIT_DIR'] = str((ROOT / split_dir).resolve())
            hsi, lidar, train, test, gt = load_data(dataset)
            stats = ROOT / 'results' / 'experiments' / f'{ref}_split{split}' / dataset / 'normalization_stats.json'
            hsi_n, lidar_n = normalize_with_stats(hsi, lidar, str(stats))
            lidar_n = lidar_n[..., None] if lidar_n.ndim == 2 else lidar_n
            seeds = load_seeds_from_json(str(ROOT / split_dir / f'seeds_{dataset.lower()}.json'))
            gold = np.zeros(gt.shape, dtype=bool)
            for coords_list in seeds.values():
                for r, c in coords_list:
                    gold[r, c] = True
            cands, coords = class_candidates(hsi_n, lidar_n, gt, seeds, gold, test != 0, cfg)
            union = np.zeros(len(coords), dtype=int)
            for order, _ in cands.values():
                union[order] += 1
            ca = contested_accuracy(cands, coords, gt)
            if ca:
                contested_rows.append({'dataset': dataset, 'split': split, **ca})
            for ratio in (0.10, 0.05):
                ids = sorted(cands)
                purities = [simulate(cands, coords, gt, ratio, 'independent', order=list(rng.permutation(ids)))['purity'] for _ in range(20)]
                order_rows.append({'dataset': dataset, 'split': split, 'topk': ratio,
                                   'purity_ascending': simulate(cands, coords, gt, ratio, 'independent')['purity'],
                                   'purity_descending': simulate(cands, coords, gt, ratio, 'independent', order=ids[::-1])['purity'],
                                   'purity_random_mean': float(np.mean(purities)), 'purity_random_std': float(np.std(purities)),
                                   'purity_competitive': simulate(cands, coords, gt, ratio, 'competitive')['purity']})
            gate_pass = int((union > 0).sum())
            gate_multi = int((union > 1).sum())
            for ratio in (0.10, 0.05):
                sel_count = np.zeros(len(coords), dtype=int)
                for order, _ in cands.values():
                    if len(order):
                        sel_count[order[:topk(len(order), ratio)]] += 1
                total_slots = int(sel_count.sum())
                base = {
                    'dataset': dataset, 'split': split, 'topk': ratio,
                    'gate_pass_pixels': gate_pass,
                    'gate_multi_class_pixels': gate_multi,
                    'admitted_slots': total_slots,
                    'conflicted_slots': int(sel_count[sel_count > 1].sum()),
                    'conflicted_pixels': int((sel_count > 1).sum()),
                }
                for mode in ('independent', 'competitive'):
                    rows.append({**base, 'mode': mode, **simulate(cands, coords, gt, ratio, mode)})
            print(dataset, split, 'gate_pass', gate_pass, 'multi-class', gate_multi)
    with (OUT / f'conflict_statistics{suffix}.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name, data in ((f'contested_accuracy{suffix}.csv', contested_rows), (f'order_sensitivity{suffix}.csv', order_rows)):
        with (OUT / name).open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    print('wrote', OUT / 'conflict_statistics.csv')


if __name__ == '__main__':
    main()
