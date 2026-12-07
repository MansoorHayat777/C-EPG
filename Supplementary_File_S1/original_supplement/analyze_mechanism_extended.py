"""Extended mechanism analyses from existing outputs (no retraining).

1. mechanism_per_split.csv : per split, overlap rate, collision/non-minimal rates, order sensitivity, purity change and OA change.
2. margin_bins.csv         : ownership on the affected set {|A_i|>1} stratified by the best-vs-second-best score margin.
3. pool_difference.csv     : exact differences between the independent and competitive pools, per split and budget.
4. class_matched.csv       : class-level ownership gained/lost, purity and accuracy change at matched budgets (dev protocol).
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np
import scipy.io as sio
from scipy.stats import spearmanr

from analyze_class_mechanism import per_class
from analyze_conflicts import class_candidates
from config_epg import DATASET_CONFIG, get_epg_config
from dataset_epg import load_data
from epg_module import normalize_with_stats
from generate_seeds import load_seeds_from_json

ROOT = Path(__file__).resolve().parent
EXP = ROOT / 'results' / 'experiments'
OUT = ROOT / 'paper_assets' / 'analysis'
SPLITS = (42, 123, 2021, 3407, 9999)
SETUP = {
    'MUUFL': ('protocols/MUUFL-Inductive-v1', {('ind', 10): 'muufl_inductive_v1_pgpl_baseline', ('comp', 10): 'muufl_inductive_v1_competitive_epg_topk_010',
                                             ('ind', 5): 'muufl_inductive_v1_epg_topk_005', ('comp', 5): 'muufl_inductive_v1_competitive_epg_topk_005'}),
    'Trento': ('protocols/Trento-Inductive-v1', {('ind', 10): 'trento_inductive_v1_pgpl_baseline', ('comp', 10): 'trento_inductive_v1_competitive_epg_topk_010',
                                                ('ind', 5): 'trento_inductive_v1_epg_topk_005', ('comp', 5): 'trento_inductive_v1_competitive_epg'}),
}


def write(name, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8') as h:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(h, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def rho_of(rho):
    return rho / 100


def summary(ds, key, split):
    return json.loads((EXP / f'{SETUP[ds][1][key]}_split{split}' / ds / 'summary.json').read_text())


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    conflict = list(csv.DictReader(open(OUT / 'conflict_statistics.csv', encoding='utf-8')))
    order = list(csv.DictReader(open(OUT / 'order_sensitivity.csv', encoding='utf-8')))
    per_split = []
    for ds in SETUP:
        for split in SPLITS:
            row = {'dataset': ds, 'split': split}
            for rho in (10, 5):
                key = str(rho / 100)
                ind = [r for r in conflict if r['dataset'] == ds and int(r['split']) == split and r['topk'] == key and r['mode'] == 'independent'][0]
                comp = [r for r in conflict if r['dataset'] == ds and int(r['split']) == split and r['topk'] == key and r['mode'] == 'competitive'][0]
                o = [r for r in order if r['dataset'] == ds and int(r['split']) == split and float(r['topk']) == rho / 100][0]
                row['omega_pct'] = 100 * int(ind['gate_multi_class_pixels']) / int(ind['gate_pass_pixels'])
                row[f'collision_pct_{rho}'] = 100 * int(ind['conflicted_slots']) / int(ind['admitted_slots'])
                row[f'nonminimal_pct_{rho}'] = 100 * float(ind['non_minimal_admission'])
                row[f'order_gap_pp_{rho}'] = 100 * abs(float(o['purity_ascending']) - float(o['purity_descending']))
                row[f'd_purity_pp_{rho}'] = 100 * (float(comp['purity']) - float(ind['purity']))
                row[f'd_oa_{rho}'] = summary(ds, ('comp', rho), split)['oa'] * 100 - summary(ds, ('ind', rho), split)['oa'] * 100
            per_split.append(row)
    write('mechanism_per_split.csv', per_split)

    print('--- rank associations with dOA (n=5 per dataset; n=10 pooled) ---')
    for rho in (10, 5):
        for scope in ('MUUFL', 'Trento', 'pooled'):
            rs = [r for r in per_split if scope == 'pooled' or r['dataset'] == scope]
            for key in ('omega_pct', f'collision_pct_{rho}', f'nonminimal_pct_{rho}', f'd_purity_pp_{rho}'):
                x = [r[key] for r in rs]
                if len(set(x)) < 2:
                    continue
                rho_s, p = spearmanr(x, [r[f'd_oa_{rho}'] for r in rs])
                print(f'rho={rho}% {scope:6s} Spearman(dOA, {key:22s}) = {rho_s:+.2f} (p={p:.2f}, n={len(rs)})')

    margin_rows, pool_rows, class_rows = [], [], []
    for ds, (root, names) in SETUP.items():
        manifest = json.loads((ROOT / root / 'protocol.json').read_text(encoding='utf-8'))
        cfg = get_epg_config(ds)
        class_names = DATASET_CONFIG[ds]['class_names']
        pooled = {k: [] for k in ('margin', 'owner_ok', 'last_ok', 'differ', 'claimable', 'nclaim')}
        acc = {(c, rho): [] for c in range(1, len(class_names) + 1) for rho in (10, 5)}
        cls = {(c, rho): [] for c in range(1, len(class_names) + 1) for rho in (10, 5)}
        for item in manifest['splits']:
            split = item['split_seed']
            sd = Path(item['directory'])
            os.environ[f'PGPL_{ds.upper()}_SPLIT_DIR'] = str((ROOT / sd).resolve())
            hsi, lidar, _, test, gt = load_data(ds)
            stats = EXP / f"{names[('ind', 10)]}_split{split}" / ds / 'normalization_stats.json'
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
            multi = claim.sum(0) > 1
            s_multi = np.sort(score[:, multi], axis=0)
            owner = ids[np.argmin(score[:, multi], axis=0)]
            last = np.array([ids[np.where(claim[:, i])[0].max()] for i in np.where(multi)[0]])
            t = truth[multi]
            pooled['margin'] += list(s_multi[1] - s_multi[0])
            pooled['owner_ok'] += list(owner == t)
            pooled['last_ok'] += list(last == t)
            pooled['differ'] += list(owner != last)
            pooled['claimable'] += [bool(claim[np.where(ids == tt)[0][0], i]) if tt in ids else False for tt, i in zip(t, np.where(multi)[0])]
            pooled['nclaim'] += list(claim.sum(0)[multi])

            test_mask = sio.loadmat(ROOT / sd / 'test_mask.mat')['test_mask'].astype(bool)
            for rho in (10, 5):
                a = np.load(EXP / f"{names[('ind', rho)]}_split{split}" / ds / 'epg_labels.npy')
                b = np.load(EXP / f"{names[('comp', rho)]}_split{split}" / ds / 'epg_labels.npy')
                sa, sb = a > 0, b > 0
                both = sa & sb
                pool_rows.append({'dataset': ds, 'split': split, 'rho_pct': rho, 'pool_independent': int(sa.sum()), 'pool_competitive': int(sb.sum()),
                                  'identical_pairs': int(((a == b) & both).sum()), 'relabeled': int(((a != b) & both).sum()),
                                  'only_independent': int((sa & ~sb).sum()), 'only_competitive': int((sb & ~sa).sum()),
                                  'd_oa': summary(ds, ('comp', rho), split)['oa'] * 100 - summary(ds, ('ind', rho), split)['oa'] * 100})
                pa = np.load(EXP / f"{names[('ind', rho)]}_split{split}" / ds / 'full_inference_map.npy').astype(int)
                pb = np.load(EXP / f"{names[('comp', rho)]}_split{split}" / ds / 'full_inference_map.npy').astype(int)
                mech = per_class(cands, coords, rho / 100)
                for c in range(1, len(class_names) + 1):
                    m = test_mask & (gt == c)
                    if not m.any():
                        continue
                    ia, ib = (a == c), (b == c)
                    cls[(c, rho)].append({
                        'd_acc': 100 * ((pb[m] == c).mean() - (pa[m] == c).mean()),
                        'gained': int((ib & ~ia).sum()), 'lost': int((ia & ~ib).sum()), 'pool_ind': int(ia.sum()), 'pool_comp': int(ib.sum()),
                        'pur_ind': float((gt[ia] == c).mean()) if ia.any() else np.nan, 'pur_comp': float((gt[ib] == c).mean()) if ib.any() else np.nan,
                        'multi': mech[c]['multi_claim_frac'] if c in mech else np.nan, 'nonmin': mech[c]['nonminimal_frac'] if c in mech else np.nan})
            print(ds, split, 'done', flush=True)

        margin = np.array(pooled['margin'])
        edges = np.quantile(margin, [0, 1 / 3, 2 / 3, 1.0])
        for b in range(3):
            sel = (margin >= edges[b]) & (margin <= edges[b + 1] if b == 2 else margin < edges[b + 1])
            margin_rows.append({'dataset': ds, 'margin_tercile': ['small', 'medium', 'large'][b], 'margin_lo': edges[b], 'margin_hi': edges[b + 1],
                                'n': int(sel.sum()), 'order_rule_differs_from_owner': float(np.mean(np.array(pooled['differ'])[sel])),
                                'acc_owner_min_score': float(np.mean(np.array(pooled['owner_ok'])[sel])),
                                'acc_last_writer': float(np.mean(np.array(pooled['last_ok'])[sel])),
                                'true_class_among_claimants': float(np.mean(np.array(pooled['claimable'])[sel]))})
        nc = np.array(pooled['nclaim'])
        margin_rows.append({'dataset': ds, 'margin_tercile': 'ALL', 'margin_lo': edges[0], 'margin_hi': edges[3], 'n': len(nc),
                            'order_rule_differs_from_owner': float(np.mean(pooled['differ'])),
                            'acc_owner_min_score': float(np.mean(pooled['owner_ok'])), 'acc_last_writer': float(np.mean(pooled['last_ok'])),
                            'true_class_among_claimants': float(np.mean(pooled['claimable'])),
                            'claimants_2': float((nc == 2).mean()), 'claimants_3': float((nc == 3).mean()), 'claimants_4plus': float((nc >= 4).mean())})
        for rho in (10, 5):
            for c, name in enumerate(class_names, start=1):
                rows = cls[(c, rho)]
                if not rows:
                    continue
                m = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}
                class_rows.append({'dataset': ds, 'rho_pct': rho, 'class': name, **m})

    write('margin_bins.csv', margin_rows)
    write('pool_difference.csv', pool_rows)
    write('class_matched.csv', class_rows)
    print('--- margin bins ---')
    for r in margin_rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    print('--- pool differences ---')
    for r in pool_rows:
        print(r)
    print('--- class-level (matched budgets): Spearman across classes ---')
    for ds in SETUP:
        for rho in (10, 5):
            rs = [r for r in class_rows if r['dataset'] == ds and r['rho_pct'] == rho]
            for key in ('multi', 'nonmin'):
                print(f'{ds} rho={rho}% Spearman(dAcc, {key}) = {spearmanr([r[key] for r in rs], [r["d_acc"] for r in rs])[0]:+.2f} (n={len(rs)})')
            reassigned = [(r['gained'] + r['lost']) / max(r['pool_ind'], 1) for r in rs]
            print(f'{ds} rho={rho}% Spearman(dAcc, reassigned fraction) = {spearmanr(reassigned, [r["d_acc"] for r in rs])[0]:+.2f}')
            dpur = [r['pur_comp'] - r['pur_ind'] for r in rs]
            ok = [i for i, v in enumerate(dpur) if not np.isnan(v)]
            print(f'{ds} rho={rho}% Spearman(dAcc, dPurity) = {spearmanr([dpur[i] for i in ok], [rs[i]["d_acc"] for i in ok])[0]:+.2f} (n={len(ok)})')


if __name__ == '__main__':
    main()
