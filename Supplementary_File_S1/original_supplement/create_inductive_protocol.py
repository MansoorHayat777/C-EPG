"""Create reproducible, label-sequestered few-shot HSI--LiDAR protocols."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import scipy.io as sio


SPECS = {
    'Trento': {'gt': ('Trento', 'gt.mat', 'gt'), 'classes': 6, 'shots': 5},
    'MUUFL': {'gt': ('MUUFL', 'gt.mat', 'gt'), 'classes': 11, 'shots': 2},
}


def digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description='Create a fixed inductive few-shot protocol.')
    parser.add_argument('--dataset', required=True, choices=sorted(SPECS))
    parser.add_argument('--data-root', default=os.environ.get('PGPL_DATA_ROOT', 'data'))
    parser.add_argument('--output-root')
    parser.add_argument('--protocol-name')
    parser.add_argument('--support-fraction', type=float, default=0.80)
    parser.add_argument('--shots', type=int)
    parser.add_argument('--split-seeds', default='42,123,2021,3407,9999')
    args = parser.parse_args()
    if not 0 < args.support_fraction < 1:
        raise ValueError('--support-fraction must be in (0, 1).')
    spec = SPECS[args.dataset]
    shots = args.shots if args.shots is not None else spec['shots']
    if shots < 1:
        raise ValueError('--shots must be positive.')
    split_seeds = [int(item.strip()) for item in args.split_seeds.split(',') if item.strip()]
    if not split_seeds:
        raise ValueError('At least one split seed is required.')

    folder, filename, key = spec['gt']
    gt_path = Path(args.data_root) / folder / filename
    if not gt_path.is_file():
        raise FileNotFoundError(f'Ground-truth file not found: {gt_path}')
    gt = np.asarray(sio.loadmat(gt_path)[key], dtype=np.int16)
    gt[gt < 0] = 0
    class_ids = list(range(1, spec['classes'] + 1))
    missing = [class_id for class_id in class_ids if not np.any(gt == class_id)]
    if missing:
        raise ValueError(f'Missing expected classes in {gt_path}: {missing}')

    protocol_name = args.protocol_name or f'{args.dataset}-Inductive-v1'
    root = Path(args.output_root or f'protocols/{protocol_name}')
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        'protocol': protocol_name, 'dataset': args.dataset,
        'source_gt': str(gt_path), 'support_fraction': args.support_fraction,
        'shots_per_class': shots, 'split_seeds': split_seeds, 'splits': [],
    }
    for split_seed in split_seeds:
        rng = np.random.default_rng(split_seed)
        support = np.zeros_like(gt)
        test = np.zeros_like(gt)
        seeds: dict[str, list[list[int]]] = {}
        counts: dict[str, dict[str, int]] = {}
        for class_id in class_ids:
            coords = np.argwhere(gt == class_id)
            order = rng.permutation(len(coords))
            n_support = min(max(shots, int(round(len(coords) * args.support_fraction))), len(coords) - 1)
            if n_support < shots:
                raise ValueError(f'Class {class_id} has insufficient pixels for {shots}-shot splitting.')
            support_coords, test_coords = coords[order[:n_support]], coords[order[n_support:]]
            support[support_coords[:, 0], support_coords[:, 1]] = class_id
            test[test_coords[:, 0], test_coords[:, 1]] = class_id
            chosen = support_coords[rng.choice(n_support, size=shots, replace=False)]
            seeds[f'class_{class_id}'] = chosen.astype(int).tolist()
            counts[str(class_id)] = {'total': int(len(coords)), 'support': int(n_support), 'test': int(len(test_coords)), 'seeds': shots}
        split_dir = root / f'split_{split_seed}'
        split_dir.mkdir(exist_ok=True)
        sio.savemat(split_dir / 'support_mask.mat', {'support_mask': support})
        sio.savemat(split_dir / 'test_mask.mat', {'test_mask': test})
        (split_dir / f'seeds_{args.dataset.lower()}.json').write_text(json.dumps(seeds, indent=2), encoding='utf-8')
        metadata = {'protocol': protocol_name, 'split_seed': split_seed, 'class_counts': counts,
                    'support_mask_sha256': digest(support), 'test_mask_sha256': digest(test)}
        (split_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        manifest['splits'].append({'directory': str(split_dir), **metadata})
        print(f'split_{split_seed}: support={np.count_nonzero(support)}, test={np.count_nonzero(test)}, seeds={shots * len(class_ids)}')
    (root / 'protocol.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Protocol written to: {root.resolve()}')


if __name__ == '__main__':
    main()
