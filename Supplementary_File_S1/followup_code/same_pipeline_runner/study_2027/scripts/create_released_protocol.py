"""Create the released-split few-shot protocol for a dataset with fixed public
training and testing maps (currently Augsburg, S2FL release).

For every split seed:
  support_mask = the released training map (fixed; 761 labelled pixels on Augsburg)
  test_mask    = the released testing map  (fixed; 77,533 labelled pixels)
  seeds        = K labelled pixels per class drawn ONLY from the released training
                 map with numpy.random.default_rng(split_seed)
Only the seeds change between split seeds; the test set is identical.

Candidate domain. The released training map is sparse, so the GT-occupied
candidate domain used by the pixel-stratified protocol (gt != 0, minus test and
seeds) would contain only the 761 - 7K training pixels. This protocol therefore
uses the label-blind raw-data mask (`--candidate-mask raw_data` in main_epg.py and
run_selector_analysis.py): every pixel with finite, nonzero HSI and finite DSM that
is not a released test pixel and not a seed. Unlabelled pixels, including those
next to or between test pixels, remain usable as unlabelled data; released test
pixels are never candidates (main_epg/epg_sample_selection exclude test_mask, and
run_selector_analysis.py asserts it). Patches centred on candidates can contain
neighbouring test pixels' spectra as spatial context, as for any patch-based
method; test labels are never read before evaluation.

Output: protocols/<Dataset>-Released-v1/split_<seed>/{support_mask.mat,
test_mask.mat, seeds_<dataset>.json, metadata.json} and protocol.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[2]
SPECS = {
    'Augsburg': {'train': ('Augsburg', 'TRLabel.mat', 'TRLabel'),
                 'test': ('Augsburg', 'TSLabel.mat', 'TSLabel'),
                 'gt': ('Augsburg', 'gt.mat', 'gt'), 'classes': 7, 'shots': 5},
}


def digest(array):
    # Same convention as create_inductive_protocol.py (raw bytes of the mask).
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_or_check(path, payload_bytes):
    if path.exists():
        if path.read_bytes() != payload_bytes:
            raise RuntimeError(f'{path} exists with different content; inspect before overwriting')
        return
    path.write_bytes(payload_bytes)


def save_mask(path, key, array):
    if path.exists():
        prior = np.asarray(sio.loadmat(path)[key])
        if not (prior.dtype == array.dtype and np.array_equal(prior, array)):
            raise RuntimeError(f'{path} exists with different content; inspect before overwriting')
        return
    sio.savemat(path, {key: array})


def main():
    parser = argparse.ArgumentParser(description='Create a released-split few-shot protocol.')
    parser.add_argument('--dataset', default='Augsburg', choices=sorted(SPECS))
    parser.add_argument('--data-root', default=str(ROOT / 'data'))
    parser.add_argument('--split-seeds', default='42,123,2021,3407,9999')
    parser.add_argument('--shots', type=int)
    args = parser.parse_args()
    spec = SPECS[args.dataset]
    shots = args.shots if args.shots is not None else spec['shots']
    split_seeds = [int(s) for s in args.split_seeds.split(',') if s.strip()]
    paths = {k: Path(args.data_root) / spec[k][0] / spec[k][1] for k in ('train', 'test', 'gt')}
    train = np.asarray(sio.loadmat(paths['train'])[spec['train'][2]], dtype=np.int16)
    test = np.asarray(sio.loadmat(paths['test'])[spec['test'][2]], dtype=np.int16)
    gt = np.asarray(sio.loadmat(paths['gt'])[spec['gt'][2]], dtype=np.int16)
    if np.any((train > 0) & (test > 0)):
        raise ValueError('Released training and testing maps overlap')
    if not np.array_equal(np.where(train > 0, train, test), gt):
        raise ValueError('gt is not the union of the released maps')
    class_ids = list(range(1, spec['classes'] + 1))
    for c in class_ids:
        if np.sum(train == c) < shots:
            raise ValueError(f'Class {c} has fewer than {shots} released training pixels')
    protocol_name = f'{args.dataset}-Released-v1'
    root = ROOT / 'protocols' / protocol_name
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        'protocol': protocol_name, 'dataset': args.dataset,
        'description': ('Released training/testing maps. support_mask = released training map, '
                        'test_mask = released testing map (both fixed across split seeds); K seeds '
                        'per class drawn only from the released training map with '
                        'numpy.random.default_rng(split_seed).'),
        'candidate_mask_required': 'raw_data',
        'candidate_domain_note': (
            'Run with --candidate-mask raw_data. Candidates are all valid (finite, nonzero HSI; '
            'finite DSM) pixels that are neither released test pixels nor seeds; this mask uses no '
            'labels. Unlabelled pixels near test pixels remain usable as unlabelled data; test pixels '
            'are never candidates. The GT-occupied domain would contain only the released training '
            'pixels minus seeds.'),
        'sources': {k: {'path': str(p.relative_to(ROOT)).replace('\\', '/'), 'sha256': file_sha256(p)}
                    for k, p in paths.items()},
        'shots_per_class': shots, 'split_seeds': split_seeds, 'splits': [],
    }
    for split_seed in split_seeds:
        rng = np.random.default_rng(split_seed)
        seeds, counts = {}, {}
        for c in class_ids:
            coords = np.argwhere(train == c)
            chosen = coords[rng.choice(len(coords), size=shots, replace=False)]
            seeds[f'class_{c}'] = chosen.astype(int).tolist()
            counts[str(c)] = {'total': int(np.sum(gt == c)), 'support': int(len(coords)),
                              'test': int(np.sum(test == c)), 'seeds': shots}
        split_dir = root / f'split_{split_seed}'
        split_dir.mkdir(exist_ok=True)
        save_mask(split_dir / 'support_mask.mat', 'support_mask', train)
        save_mask(split_dir / 'test_mask.mat', 'test_mask', test)
        seed_path = split_dir / f'seeds_{args.dataset.lower()}.json'
        write_or_check(seed_path, json.dumps(seeds, indent=2).encode('utf-8'))
        metadata = {'protocol': protocol_name, 'split_seed': split_seed, 'class_counts': counts,
                    'support_mask_sha256': digest(train), 'test_mask_sha256': digest(test),
                    'seeds_sha256': file_sha256(seed_path),
                    'seed_rule': f'numpy.random.default_rng({split_seed}); per class in order 1..'
                                 f'{len(class_ids)}: rng.choice(n_train_pixels_of_class, {shots}, '
                                 'replace=False) over np.argwhere(TRLabel == class) (row-major order)',
                    'candidate_mask_required': 'raw_data'}
        write_or_check(split_dir / 'metadata.json', json.dumps(metadata, indent=2).encode('utf-8'))
        manifest['splits'].append({'directory': str(split_dir.relative_to(ROOT)).replace('\\', '/'),
                                   **metadata})
        print(f'split_{split_seed}: support={int(np.count_nonzero(train))}, '
              f'test={int(np.count_nonzero(test))}, seeds={shots * len(class_ids)}')
    write_or_check(root / 'protocol.json', json.dumps(manifest, indent=2).encode('utf-8'))
    print(f'Protocol written to: {root}')


if __name__ == '__main__':
    main()
