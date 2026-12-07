"""Create the reproducible MUUFL-Inductive-v1 few-shot evaluation protocol.

The script uses labels only once, to construct fixed support/test masks.  At
training time, labels outside the supplied seed JSON are never read by PGPL.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import scipy.io as sio


DEFAULT_SPLIT_SEEDS = (42, 123, 2021, 3407, 9999)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Create MUUFL-Inductive-v1 split files.')
    parser.add_argument('--data-root', default=os.environ.get('PGPL_DATA_ROOT', 'data'))
    parser.add_argument('--output-root', default='protocols/MUUFL-Inductive-v1')
    parser.add_argument('--protocol-name', default='MUUFL-Inductive-v1')
    parser.add_argument('--support-fraction', type=float, default=0.80)
    parser.add_argument('--shots', type=int, default=2)
    parser.add_argument('--split-seeds', default=','.join(map(str, DEFAULT_SPLIT_SEEDS)))
    return parser.parse_args()


def _mask_digest(mask: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(mask).tobytes()).hexdigest()


def main() -> None:
    args = parse_args()
    if not 0 < args.support_fraction < 1:
        raise ValueError('--support-fraction must be in (0, 1).')
    if args.shots < 1:
        raise ValueError('--shots must be positive.')

    split_seeds = tuple(int(item.strip()) for item in args.split_seeds.split(',') if item.strip())
    if not split_seeds:
        raise ValueError('At least one split seed is required.')

    gt_path = Path(args.data_root) / 'MUUFL' / 'gt.mat'
    if not gt_path.is_file():
        raise FileNotFoundError(f'MUUFL labels not found: {gt_path}')
    gt = np.asarray(sio.loadmat(gt_path)['gt'], dtype=np.int16)
    gt[gt < 0] = 0
    classes = tuple(int(value) for value in np.unique(gt) if value > 0)
    if classes != tuple(range(1, 12)):
        raise ValueError(f'Expected MUUFL classes 1..11, found {classes}.')

    root = Path(args.output_root)
    root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, object] = {
        'protocol': args.protocol_name,
        'description': (
            'Five fixed pixel-stratified splits. Eighty percent of each class forms the '
            'label-hidden support domain; two labelled seeds per class are exposed. '
            'The remaining twenty percent is a held-out test domain.'
        ),
        'source_gt': str(gt_path),
        'support_fraction': args.support_fraction,
        'shots_per_class': args.shots,
        'split_seeds': list(split_seeds),
        'splits': [],
    }

    for split_seed in split_seeds:
        rng = np.random.default_rng(split_seed)
        support = np.zeros_like(gt)
        test = np.zeros_like(gt)
        seeds: dict[str, list[list[int]]] = {}
        class_counts: dict[str, dict[str, int]] = {}

        for class_id in classes:
            coordinates = np.argwhere(gt == class_id)
            permutation = rng.permutation(len(coordinates))
            n_support = max(args.shots, int(round(len(coordinates) * args.support_fraction)))
            n_support = min(n_support, len(coordinates) - 1)
            if n_support < args.shots:
                raise ValueError(f'Class {class_id} lacks enough pixels for {args.shots}-shot splitting.')
            support_coords = coordinates[permutation[:n_support]]
            test_coords = coordinates[permutation[n_support:]]
            support[support_coords[:, 0], support_coords[:, 1]] = class_id
            test[test_coords[:, 0], test_coords[:, 1]] = class_id

            seed_indices = rng.choice(n_support, size=args.shots, replace=False)
            selected = support_coords[seed_indices]
            seeds[f'class_{class_id}'] = selected.astype(int).tolist()
            class_counts[str(class_id)] = {
                'total': int(len(coordinates)), 'support': int(n_support),
                'test': int(len(test_coords)), 'seeds': args.shots,
            }

        split_dir = root / f'split_{split_seed}'
        split_dir.mkdir(exist_ok=True)
        sio.savemat(split_dir / 'support_mask.mat', {'support_mask': support})
        sio.savemat(split_dir / 'test_mask.mat', {'test_mask': test})
        with open(split_dir / 'seeds_muufl.json', 'w', encoding='utf-8') as handle:
            json.dump(seeds, handle, indent=2)
        metadata = {
            'protocol': args.protocol_name, 'split_seed': split_seed,
            'class_counts': class_counts, 'support_mask_sha256': _mask_digest(support),
            'test_mask_sha256': _mask_digest(test),
        }
        with open(split_dir / 'metadata.json', 'w', encoding='utf-8') as handle:
            json.dump(metadata, handle, indent=2)
        summary['splits'].append({'directory': str(split_dir), **metadata})
        print(f'split_{split_seed}: support={np.count_nonzero(support)}, test={np.count_nonzero(test)}, seeds={args.shots * len(classes)}')

    with open(root / 'protocol.json', 'w', encoding='utf-8') as handle:
        json.dump(summary, handle, indent=2)
    print(f'\nProtocol written to: {root.resolve()}')


if __name__ == '__main__':
    main()
