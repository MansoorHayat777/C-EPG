"""Convert the S2FL Augsburg HS-SAR-DSM release into the PGPL data layout.

Source (third-party download, opened as data only with scipy.io.loadmat):
  data/_incoming/augsburg_s2fl/Datasets/HS-SAR-DSM Augsburg/
    data_HS_LR.mat  -> 'data_HS_LR' (332, 485, 180) uint16   (HSI)
    data_DSM.mat    -> 'data_DSM'   (332, 485)      float64  (DSM, one channel)
    TrainImage.mat  -> 'TrainImage' (332, 485)      uint8    (released training map)
    TestImage.mat   -> 'TestImage'  (332, 485)      float32  (released test map, integer valued)
The SAR file (data_SAR_HR.mat) is not used: PGPL's gate needs an elevation channel.

Output (data/Augsburg/), mirroring data/Trento:
  HSI.mat     {'HSI'}     HSI values unchanged (uint16)
  LiDAR.mat   {'LiDAR'}   DSM values unchanged (float64, 2-D; the loader adds the channel axis)
  gt.mat      {'gt'}      released train map union released test map (uint8; disjoint, checked)
  TRLabel.mat {'TRLabel'} released training map (uint8)
  TSLabel.mat {'TSLabel'} released test map (cast float32 -> uint8 after an exact-integer check)
  provenance.json         source paths + sha256, output sha256, array hashes, class counts

No resampling, band selection, rescaling or relabelling is applied. Re-running is
safe: existing outputs are accepted only if their arrays are identical.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'data' / '_incoming' / 'augsburg_s2fl' / 'Datasets' / 'HS-SAR-DSM Augsburg'
DST = ROOT / 'data' / 'Augsburg'
SOURCES = {'hsi': ('data_HS_LR.mat', 'data_HS_LR'), 'dsm': ('data_DSM.mat', 'data_DSM'),
           'train': ('TrainImage.mat', 'TrainImage'), 'test': ('TestImage.mat', 'TestImage')}


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def array_sha256(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(a.dtype.str.encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def counts(label_map):
    ids, n = np.unique(label_map[label_map > 0], return_counts=True)
    return {str(int(i)): int(c) for i, c in zip(ids, n)}


def main():
    raw = {}
    for name, (filename, key) in SOURCES.items():
        mat = sio.loadmat(SRC / filename)
        raw[name] = np.asarray(mat[key])
    hsi, dsm, train, test = raw['hsi'], raw['dsm'], raw['train'], raw['test']
    grid = hsi.shape[:2]
    if not (hsi.ndim == 3 and dsm.shape == grid and train.shape == grid and test.shape == grid):
        raise ValueError(f'Grids not aligned: {hsi.shape}, {dsm.shape}, {train.shape}, {test.shape}')
    if not (np.all(np.isfinite(test)) and np.all(np.mod(test, 1) == 0) and test.min() >= 0 and test.max() <= 255):
        raise ValueError('TestImage is not an exact non-negative integer map')
    if not np.all(np.isfinite(dsm)):
        raise ValueError('DSM has non-finite values')
    train_u8 = train.astype(np.uint8)
    test_u8 = test.astype(np.uint8)
    if not (np.array_equal(train_u8, train) and np.array_equal(test_u8.astype(test.dtype), test)):
        raise ValueError('Label maps changed under uint8 cast')
    overlap = int(np.sum((train_u8 > 0) & (test_u8 > 0)))
    if overlap:
        raise ValueError(f'Released train/test maps overlap in {overlap} pixels')
    gt = np.where(train_u8 > 0, train_u8, test_u8).astype(np.uint8)
    outputs = {'HSI.mat': ('HSI', hsi), 'LiDAR.mat': ('LiDAR', dsm), 'gt.mat': ('gt', gt),
               'TRLabel.mat': ('TRLabel', train_u8), 'TSLabel.mat': ('TSLabel', test_u8)}
    DST.mkdir(parents=True, exist_ok=True)
    for filename, (key, array) in outputs.items():
        path = DST / filename
        if path.exists():
            prior = np.asarray(sio.loadmat(path)[key])
            if not (prior.dtype == array.dtype and np.array_equal(prior, array)):
                raise RuntimeError(f'{path} exists with different content; inspect before overwriting')
            continue
        sio.savemat(path, {key: array})
        back = np.asarray(sio.loadmat(path)[key])
        if not (back.dtype == array.dtype and np.array_equal(back, array)):
            raise RuntimeError(f'Round trip changed {path}')
    provenance = {
        'dataset': 'Augsburg (S2FL release, HS-SAR-DSM Augsburg; HSI + DSM used, SAR unused)',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'script': str(Path(__file__).relative_to(ROOT)).replace('\\', '/'),
        'script_sha256': file_sha256(Path(__file__)),
        'transformations': [
            'HSI and DSM values copied unchanged (no resampling, band selection or rescaling)',
            'TestImage cast float32 -> uint8 after checking every value is an exact integer in [0, 255]',
            'gt = TrainImage where TrainImage > 0, else TestImage (maps are disjoint; checked)',
        ],
        'sources': {name: {'path': str((SRC / filename).relative_to(ROOT)).replace('\\', '/'),
                           'variable': key, 'sha256': file_sha256(SRC / filename),
                           'shape': list(raw[name].shape), 'dtype': str(raw[name].dtype)}
                    for name, (filename, key) in SOURCES.items()},
        'outputs': {filename: {'path': str((DST / filename).relative_to(ROOT)).replace('\\', '/'),
                               'variable': key, 'sha256': file_sha256(DST / filename),
                               'array_sha256': array_sha256(array),
                               'shape': list(array.shape), 'dtype': str(array.dtype)}
                    for filename, (key, array) in outputs.items()},
        'class_counts': {'TRLabel': counts(train_u8), 'TSLabel': counts(test_u8), 'gt': counts(gt)},
        'train_test_overlap_pixels': overlap,
        'hsi_value_range': [int(hsi.min()), int(hsi.max())],
        'dsm_value_range': [float(dsm.min()), float(dsm.max())],
    }
    prov_path = DST / 'provenance.json'
    if prov_path.exists():
        prior = json.loads(prov_path.read_text(encoding='utf-8'))
        same = all(prior.get(k) == provenance[k] for k in ('sources', 'outputs', 'class_counts'))
        if not same:
            raise RuntimeError(f'{prov_path} exists and records different sources or outputs')
        print(f'Outputs already present and identical; kept {prov_path}')
    else:
        prov_path.write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    print(f'HSI {hsi.shape} {hsi.dtype}; DSM {dsm.shape} {dsm.dtype}')
    for name in ('TRLabel', 'TSLabel', 'gt'):
        c = provenance['class_counts'][name]
        print(f'{name}: {sum(c.values())} labelled pixels; per class {c}')
    print(f'Wrote {DST.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
