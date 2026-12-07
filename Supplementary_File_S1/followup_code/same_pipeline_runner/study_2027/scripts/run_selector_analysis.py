"""Extract original EPG candidate costs once and compare selector-only pools.

The default reproduces the submitted GT-derived domain. Extension runs use
separate folders for the label-blind raw-data domain and confirmation splits.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from config_epg import get_epg_config  # noqa: E402
from dataset_epg import load_data  # noqa: E402
from epg_module import compute_normalization_stats, normalize_with_stats, epg_sample_selection  # noqa: E402
from generate_seeds import load_seeds_from_json  # noqa: E402
from study_2027.selectors import select_pseudolabels  # noqa: E402

OUT = ROOT / 'study_2027'
METHODS = ('independent', 'post_admission_min_score',
           'post_admission_min_score_refill', 'pre_admission_competitive',
           'quota_preserving_competitive', 'count_matched_score',
           'random_removal', 'conflict_removal_only',
           'fixed_ids_independent_labels', 'class_count_matched_independent')


def selector_folder(dataset, split_seed, rho, protocol_family='original',
                    candidate_mask='submitted_gt'):
    if protocol_family == 'original' and candidate_mask == 'submitted_gt':
        base = OUT / 'results' / 'selector_only'
    else:
        suite = 'raw_data' if candidate_mask == 'raw_data' else 'confirmation'
        base = OUT / 'results' / 'extensions' / suite / 'selector_only'
    return base / dataset / f'split_{split_seed}' / f'rho_{rho:.3f}'


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def extract(dataset, split_seed, rho, protocol_family='original',
            candidate_mask='submitted_gt'):
    if protocol_family == 'confirmation' and dataset != 'MUUFL':
        raise ValueError('Only MUUFL has versioned confirmation splits')
    if protocol_family == 'confirmation' and candidate_mask != 'submitted_gt':
        raise ValueError('Confirmation and raw-data checks are separate suites')
    protocol = f'{dataset}-Inductive-v1'
    if protocol_family == 'confirmation':
        protocol += '-confirmation'
    split_dir = ROOT / 'protocols' / protocol / f'split_{split_seed}'
    if not split_dir.exists():
        raise FileNotFoundError(split_dir)
    os.environ[f'PGPL_{dataset.upper()}_SPLIT_DIR'] = str(split_dir)
    hsi, lidar, support, test, gt = load_data(dataset)
    valid = ((np.all(np.isfinite(hsi), axis=2)
              & np.all(np.isfinite(lidar), axis=2)
              & (np.linalg.norm(hsi, axis=2) > 0))
             if candidate_mask == 'raw_data' else (gt != 0))
    support_mask, test_mask = support != 0, test != 0
    if np.any(support_mask & test_mask):
        raise AssertionError('Support/test masks overlap')
    seed_path = split_dir / f'seeds_{dataset.lower()}.json'
    seeds = load_seeds_from_json(str(seed_path))
    gold = np.zeros_like(valid)
    for coords in seeds.values():
        for row, col in coords:
            if not support_mask[row, col]:
                raise AssertionError('Seed outside support mask')
            gold[row, col] = True
    cfg = get_epg_config(dataset)
    folder = selector_folder(dataset, split_seed, rho, protocol_family, candidate_mask)
    folder.mkdir(parents=True, exist_ok=True)
    stats_path = folder / 'normalization_stats.json'
    cache_path = folder / 'candidate_scores.npz'
    legacy_mask_path = folder / 'legacy_mask.npy'
    legacy_labels_path = folder / 'legacy_labels.npy'
    inputs = {
        'support_mask': sha256(split_dir / 'support_mask.mat'),
        'test_mask': sha256(split_dir / 'test_mask.mat'),
        'seeds': sha256(seed_path),
        'candidate_mask': candidate_mask,
        'protocol_family': protocol_family,
    }
    if cache_path.exists() and (protocol_family != 'original' or candidate_mask != 'submitted_gt'):
        metadata_path = folder / 'input_hashes.json'
        if not metadata_path.exists():
            raise RuntimeError(f'Extension cache lacks input metadata: {cache_path}')
        prior = json.loads(metadata_path.read_text(encoding='utf-8'))
        if any(prior.get(key) != value for key, value in inputs.items()):
            raise RuntimeError(f'Extension cache input changed: {cache_path}')
        if prior.get('candidate_scores') != sha256(cache_path):
            raise RuntimeError(f'Extension cache hash changed: {cache_path}')
    if not cache_path.exists():
        compute_normalization_stats(hsi, lidar, valid & ~test_mask, str(stats_path))
        hsi_norm, lidar_norm = normalize_with_stats(hsi, lidar, str(stats_path))
        epg_sample_selection(
            hsi_norm, lidar_norm, gt, seeds, gold, test_mask,
            T_sam=cfg['T_sam'], T_h=cfg['T_h'], topk_per_class=rho,
            lambda_epg=cfg['lambda_epg'], exclude_test_from_candidates=True,
            candidate_cache_path=str(cache_path),
            selection_mask_path=str(legacy_mask_path),
            selection_labels_path=str(legacy_labels_path),
            valid_mask_override=valid if candidate_mask == 'raw_data' else None)
        (folder / 'input_hashes.json').write_text(json.dumps({**inputs,
            'candidate_scores': sha256(cache_path),
            'normalization_stats': sha256(stats_path),
            'gt_occupancy_derived': candidate_mask == 'submitted_gt',
        }, indent=2), encoding='utf-8')
    cache = np.load(cache_path)
    ids = cache['candidate_ids']
    classes = cache['candidate_class_ids']
    scores = cache['reliability_scores']
    budgets = {int(c): rho for c in cache['class_ids']}
    return folder, gt, test_mask, ids, classes, scores, budgets


def evaluate(dataset, split_seed, rho, protocol_family='original',
             candidate_mask='submitted_gt'):
    folder, gt, test_mask, ids, classes, scores, budgets = extract(
        dataset, split_seed, rho, protocol_family, candidate_mask)
    if np.any(test_mask.ravel()[ids]):
        raise AssertionError('Test coordinate admitted to candidate cache')
    selected = {}
    base_kwargs = (ids, classes, scores, np.ones(len(ids), dtype=bool), budgets)
    competitive = select_pseudolabels(*base_kwargs, 'pre_admission_competitive')
    target = len(competitive['selected_ids'])
    rows = []
    for method in METHODS:
        for replicate in (range(5) if method == 'random_removal' else range(1)):
            config = {'target_count': target} if method in ('count_matched_score', 'random_removal') else {}
            if method == 'fixed_ids_independent_labels':
                config['target_ids'] = competitive['selected_ids']
            if method == 'class_count_matched_independent':
                config['target_class_counts'] = competitive['class_counts']
            try:
                out = select_pseudolabels(*base_kwargs, method, seed=replicate, config=config)
            except ValueError as e:
                if ('Fixed IDs must be unique' in str(e) or
                        'Target per-class count is infeasible' in str(e)):
                    # Competitive IDs/class counts need not lie inside the independent
                    # pool on every split; record the control as not constructible.
                    print(f'SKIP control {method} on {dataset} split {split_seed} '
                          f'rho {rho}: {e}', flush=True)
                    continue
                raise
            name = f'{method}_seed{replicate}' if method == 'random_removal' else method
            selected[name] = out
            picked_ids, picked_labels = out['selected_ids'], out['selected_labels']
            truth = gt.ravel()[picked_ids]
            correct = truth == picked_labels
            selection_path = folder / f'{name}_selection.npz'
            if selection_path.exists():
                prior = np.load(selection_path)
                if not (np.array_equal(prior['selected_ids'], picked_ids) and
                        np.array_equal(prior['selected_labels'], picked_labels) and
                        np.array_equal(prior['selected_scores'], out['selected_scores'])):
                    raise AssertionError(f'Existing selection changed: {selection_path}')
            else:
                np.savez_compressed(selection_path, selected_ids=picked_ids,
                                    selected_labels=picked_labels,
                                    selected_scores=out['selected_scores'])
            rows.append({
                'dataset': dataset, 'split_seed': split_seed, 'rho': rho,
                'method': method, 'replicate_seed': replicate if method == 'random_removal' else '',
                'unique_selected': len(picked_ids),
                'admitted_pairs_before_dedup': out['conflict_counts']['admitted_pairs'],
                'multi_claimed_eligible': out['conflict_counts']['eligible_multi_claimed_samples'],
                'multi_admitted_before_dedup': out['conflict_counts']['admitted_multi_claimed_samples'],
                'pool_purity': float(np.mean(correct)) if len(correct) else '',
                'correct_pseudo_labels': int(np.sum(correct)),
                'mean_cost': float(np.mean(out['selected_scores'])) if len(picked_ids) else '',
                'class_counts_json': json.dumps(out['class_counts'], sort_keys=True),
                'runtime_ms': out['runtime_ms'], 'OA': '', 'AA': '',
                'macro_F1': '', 'kappa': '', 'result_level': 'selector_only',
            })
    # Shared interface reproduces the submitted legacy last-class-wins map.
    legacy_mask = np.load(folder / 'legacy_mask.npy').ravel()
    legacy_labels = np.load(folder / 'legacy_labels.npy').ravel()
    base = selected['independent']
    if not np.array_equal(np.flatnonzero(legacy_mask), base['selected_ids']):
        raise AssertionError(f'Independent IDs differ from legacy on {dataset} split {split_seed}')
    if not np.array_equal(legacy_labels[base['selected_ids']], base['selected_labels']):
        raise AssertionError(f'Independent labels differ from legacy on {dataset} split {split_seed}')
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=('MUUFL', 'Trento', 'Houston'), required=True)
    parser.add_argument('--splits', default='42,123,2021,3407,9999')
    parser.add_argument('--rho', default='0.05,0.10')
    parser.add_argument('--protocol-family', choices=('original', 'confirmation'),
                        default='original')
    parser.add_argument('--candidate-mask', choices=('submitted_gt', 'raw_data'),
                        default='submitted_gt')
    parser.add_argument('--table', default=None,
                        help='Output CSV (relative to repo root). Use for new rho values so '
                             'the submitted tables are not overwritten.')
    args = parser.parse_args()
    if args.table:
        table = ROOT / args.table
    elif args.protocol_family == 'original' and args.candidate_mask == 'submitted_gt':
        table = OUT / 'tables' / f'{args.dataset}_SELECTOR_ONLY.csv'
        if table.exists():
            raise RuntimeError(f'{table} exists; pass --table to write new rho values elsewhere')
    else:
        suite = 'raw_data' if args.candidate_mask == 'raw_data' else 'confirmation'
        table = OUT / 'tables' / 'extensions' / f'{suite}_{args.dataset}_SELECTOR_ONLY.csv'
    rows = []
    for rho in [float(x) for x in args.rho.split(',')]:
        for split in [int(x) for x in args.splits.split(',')]:
            rows.extend(evaluate(args.dataset, split, rho,
                                 args.protocol_family, args.candidate_mask))
    table.parent.mkdir(parents=True, exist_ok=True)
    with open(table, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {len(rows)} selector-only rows to {table}')


if __name__ == '__main__':
    main()
