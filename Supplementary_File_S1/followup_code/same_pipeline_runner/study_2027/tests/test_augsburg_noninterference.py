"""Augsburg additions must not change anything for MUUFL, Trento or Houston.

Compares the git HEAD versions of dataset_epg.py and config_epg.py (written by
`git show` into a temporary directory outside the repository and imported from
there) with the working-tree versions:
  1. load_data: sha256 over dtype, shape and bytes of every returned array, for
     MUUFL/Trento/Houston with no protocol variable and with
     PGPL_<DS>_SPLIT_DIR = protocols/<DS>-Inductive-v1/split_42;
  2. config: get_dataset_config / get_epg_config / get_training_config /
     get_output_config and the module-level settings for the three datasets;
  3. EPGDataset (class-balanced sampling) for label sets within 1..15: identical
     class_indices, available_classes and balanced indices under the same RNG seed.
Exit code 0 only if everything is identical. CPU only; nothing is written to the repo.

  python study_2027/tests/test_augsburg_noninterference.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ('MUUFL', 'Trento', 'Houston')
NAMES = ('HSI', 'LiDAR', 'Train', 'Test', 'GT')


def array_digest(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(a.dtype.str.encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def head_copy(filename, tmp):
    text = subprocess.check_output(['git', '-c', 'safe.directory=*', 'show', f'HEAD:{filename}'],
                                   cwd=ROOT)
    path = Path(tmp) / f'head_{filename}'
    path.write_bytes(text)
    return path


def main():
    failures = []
    os.environ['PGPL_DATA_ROOT'] = str(ROOT / 'data')  # the HEAD copy lives outside the repo
    for ds in DATASETS:
        os.environ.pop(f'PGPL_{ds.upper()}_SPLIT_DIR', None)
    with tempfile.TemporaryDirectory(prefix='pgpl_head_') as tmp:
        head_ds = load_module('head_dataset_epg', head_copy('dataset_epg.py', tmp))
        head_cfg = load_module('head_config_epg', head_copy('config_epg.py', tmp))
    sys.path.insert(0, str(ROOT))
    work_ds = load_module('work_dataset_epg', ROOT / 'dataset_epg.py')
    work_cfg = load_module('work_config_epg', ROOT / 'config_epg.py')

    # 1. load_data byte identity
    for ds in DATASETS:
        for mode in ('no protocol variable', 'split_42'):
            key = f'PGPL_{ds.upper()}_SPLIT_DIR'
            if mode == 'split_42':
                os.environ[key] = str(ROOT / 'protocols' / f'{ds}-Inductive-v1' / 'split_42')
            digests = []
            for module in (head_ds, work_ds):
                digests.append([array_digest(a) for a in module.load_data(ds)])
            os.environ.pop(key, None)
            for name, a, b in zip(NAMES, *digests):
                same = a == b
                print(f"{'SAME' if same else 'DIFF'} load_data {ds} [{mode}] {name} {a[:16]}")
                if not same:
                    failures.append(f'load_data {ds} {mode} {name}')

    # 2. configuration for existing datasets
    for ds in DATASETS:
        for fn in ('get_dataset_config', 'get_epg_config', 'get_training_config', 'get_output_config'):
            same = getattr(head_cfg, fn)(ds) == getattr(work_cfg, fn)(ds)
            print(f"{'SAME' if same else 'DIFF'} config {fn}({ds})")
            if not same:
                failures.append(f'config {fn} {ds}')
    for attr in ('CURRENT_DATASET', 'BASE_EPG_CONFIG', 'BASE_TRAINING_CONFIG', 'BASE_OUTPUT_CONFIG',
                 'DEVICE_CONFIG', 'EXPERIMENT_CONFIG'):
        same = getattr(head_cfg, attr) == getattr(work_cfg, attr)
        print(f"{'SAME' if same else 'DIFF'} config {attr}")
        if not same:
            failures.append(f'config {attr}')
    for attr in ('DATASET_CONFIG', 'EPG_CONFIG_OVERRIDES'):
        head_d, work_d = getattr(head_cfg, attr), getattr(work_cfg, attr)
        extra = sorted(set(work_d) - set(head_d))
        same = {k: work_d[k] for k in head_d} == head_d and list(work_d)[:len(head_d)] == list(head_d)
        print(f"{'SAME' if same else 'DIFF'} config {attr} existing entries; added keys: {extra}")
        if not same or set(extra) - {'Augsburg'}:
            failures.append(f'config {attr}')

    # 3. EPGDataset class-balanced sampling (label sets within 1..15)
    rng = np.random.default_rng(0)
    hsi = np.zeros((20, 20, 3), dtype=np.float32)
    lidar = np.zeros((20, 20), dtype=np.float32)
    for trial in range(30):
        n_cls = int(rng.integers(1, 16))
        classes = np.sort(rng.choice(np.arange(1, 16), size=n_cls, replace=False))
        labels = rng.choice(classes, size=int(rng.integers(n_cls, 300)))
        if trial % 3 == 0:
            labels = labels.astype(np.float64)
        pool = {'coords': rng.integers(0, 20, size=(len(labels), 2)), 'labels': labels,
                'confidences': np.ones(len(labels)), 'status': np.array(['epg'] * len(labels))}
        out = []
        for module in (head_ds, work_ds):
            d = module.EPGDataset(pool, hsi, lidar, patch_size=3, balance_classes=True)
            np.random.seed(trial)
            out.append((list(d.class_indices), [d.class_indices[k].tolist() for k in d.class_indices],
                        d.available_classes, d.num_classes, d.get_balanced_indices(257).tolist()))
        if out[0] != out[1]:
            failures.append(f'EPGDataset trial {trial}')
    print(f"{'SAME' if not any(f.startswith('EPGDataset') for f in failures) else 'DIFF'} "
          'EPGDataset class_indices / available_classes / balanced indices (30 random pools)')

    if failures:
        print(f'FAILED: {failures}')
        sys.exit(1)
    print('ALL IDENTICAL')


if __name__ == '__main__':
    main()
