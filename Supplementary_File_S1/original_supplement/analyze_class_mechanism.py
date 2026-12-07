"""Link class-level mechanism diagnostics to class-level accuracy changes.

For every class, computes (means over splits) how often its claim set overlaps other classes, how many of its
independently admitted slots collide or are non-minimal, and how much competition changes its pool; then relates
these quantities to the class-wise accuracy change C-EPG minus PGPL. Training-free; ground truth of the
label-hidden support domain is used for diagnostics only.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from analyze_conflicts import class_candidates, topk
from config_epg import DATASET_CONFIG, get_epg_config
from dataset_epg import load_data
from epg_module import normalize_with_stats
from generate_seeds import load_seeds_from_json

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'paper_assets' / 'analysis'
SETUPS = {
    'MUUFL': ('protocols/MUUFL-Inductive-v1-confirmation', 'muufl_inductive_v1_confirmation_pgpl_baseline'),
    'Trento': ('protocols/Trento-Inductive-v1', 'trento_inductive_v1_pgpl_baseline'),
}


def per_class(cands, coords, rho):
    n = len(coords)
    ids = sorted(cands)
    score = np.full((len(ids), n), np.inf)
    for k, cid in enumerate(ids):
        idx, sc = cands[cid]
        score[k, idx] = sc[idx]
    claim = np.isfinite(score)
    multi = claim.sum(0) > 1
    owner = np.where(claim.any(0), np.array(ids)[score.argmin(0)], 0)
    sel = {cid: cands[cid][0][:topk(len(cands[cid][0]), rho)] if len(cands[cid][0]) else np.array([], int) for cid in ids}
    count = np.zeros(n, int)
    for s in sel.values():
        count[s] += 1
    final = np.zeros(n, int)
    for cid in ids:
        final[sel[cid]] = cid  # last class written wins
    rows = {}
    for cid in ids:
        a = cands[cid][0]
        mine = sel[cid]
        rows[cid] = {
            'multi_claim_frac': float(multi[a].mean()) if len(a) else 0.0,
            'admitted': len(mine),
            'colliding_frac': float((count[mine] > 1).mean()) if len(mine) else 0.0,
            'lost_frac': float((final[mine] != cid).mean()) if len(mine) else 0.0,
            'nonminimal_frac': float((owner[mine] != cid).mean()) if len(mine) else 0.0,
            'owned_not_admitted_as_c': int(((owner == cid) & (final != cid) & (count > 0)).sum()),
        }
    return rows


def main() -> None:
    truth_rows = list(csv.DictReader(open(ROOT / 'paper_figure_inputs' / 'classwise_accuracy.csv', encoding='utf-8')))
    result = []
    for dataset, (root, ref) in SETUPS.items():
        manifest = json.loads((ROOT / root / 'protocol.json').read_text(encoding='utf-8'))
        cfg = get_epg_config(dataset)
        names = DATASET_CONFIG[dataset]['class_names']
        acc = {}
        for r in truth_rows:
            if r['dataset'] == dataset:
                acc.setdefault(r['class_name'], {})[r['method']] = float(r['accuracy']) * 100
        stats = {cid: [] for cid in range(1, len(names) + 1)}
        for item in manifest['splits']:
            split_dir = Path(item['directory'])
            os.environ[f'PGPL_{dataset.upper()}_SPLIT_DIR'] = str((ROOT / split_dir).resolve())
            hsi, lidar, _, test, gt = load_data(dataset)
            s = ROOT / 'results' / 'experiments' / f"{ref}_split{item['split_seed']}" / dataset / 'normalization_stats.json'
            hsi_n, lidar_n = normalize_with_stats(hsi, lidar, str(s))
            lidar_n = lidar_n[..., None] if lidar_n.ndim == 2 else lidar_n
            seeds = load_seeds_from_json(str(ROOT / split_dir / f'seeds_{dataset.lower()}.json'))
            gold = np.zeros(gt.shape, bool)
            for pts in seeds.values():
                for r_, c_ in pts:
                    gold[r_, c_] = True
            cands, coords = class_candidates(hsi_n, lidar_n, gt, seeds, gold, test != 0, cfg)
            for cid, row in per_class(cands, coords, 0.10).items():
                stats[cid].append(row)
        for cid, name in enumerate(names, start=1):
            rows = stats[cid]
            m = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
            result.append({'dataset': dataset, 'class': name, 'acc_pgpl': acc[name]['PGPL'], 'acc_cepg': acc[name]['C-EPG'],
                           'delta_acc': acc[name]['C-EPG'] - acc[name]['PGPL'], **m})
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'class_mechanism.csv').open('w', newline='', encoding='utf-8') as h:
        w = csv.DictWriter(h, fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)
    for dataset in SETUPS:
        rs = [r for r in result if r['dataset'] == dataset]
        d = [r['delta_acc'] for r in rs]
        for key in ('multi_claim_frac', 'colliding_frac', 'lost_frac', 'nonminimal_frac'):
            rho, p = spearmanr([r[key] for r in rs], d)
            print(f'{dataset} n={len(rs)} Spearman(delta_acc, {key}) = {rho:+.2f} (p={p:.3f})')


if __name__ == '__main__':
    main()
