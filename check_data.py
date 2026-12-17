"""Check prepared MUUFL Gulfport and Trento data, and regenerated split masks, against the arrays used in the article.

Usage (from the repository root):
    python check_data.py [DATA_ROOT]

DATA_ROOT defaults to the environment variable PGPL_DATA_ROOT, else Supplementary_File_S1/original_supplement/data.
The script compares SHA-256 digests of the loaded arrays (a .mat file written by scipy carries a creation time in its
header, so file digests differ between two identical preparations). Split masks are checked only where they have been
generated, against the digests in each split's metadata.json. Exit code 0 means every array present matched.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import scipy.io as sio

HERE = Path(__file__).resolve().parent
S1 = HERE / 'Supplementary_File_S1' / 'original_supplement'

# (folder, file, variable): (shape, dtype, SHA-256 of the C-contiguous array bytes)
EXPECTED = {
    ('MUUFL', 'HSI.mat', 'HSI'): ((325, 220, 64), 'float32',
                                  'c7de11fb224437c3ce1609185c592a053c0d763fb3815496e94035078a3f24f9'),
    ('MUUFL', 'LiDAR.mat', 'LiDAR'): ((325, 220, 2), 'float32',
                                      '18669a529c4ace54168fd1424d398b795094a7a73ecd5c2cd7d7bff76d6c1906'),
    ('MUUFL', 'gt.mat', 'gt'): ((325, 220), 'int16',
                                '86d5541021774c4ef7f0668cff0ea45aaf9b494dad129d2823005dea0bc39eba'),
    ('MUUFL', 'mask_train_150.mat', 'mask_train'): ((325, 220), 'int16',
                                                    '49bf56db663540ef2c90d1f47f6e8aa6b275749536a521e2f09a67850a9464c8'),
    ('MUUFL', 'mask_test_150.mat', 'mask_test'): ((325, 220), 'int16',
                                                  '437c40e8ec8f8a3d66b84d532ff71eb1df3ff434ee0903e9d7f6dc853fa8dbdc'),
    ('Trento', 'HSI.mat', 'HSI'): ((166, 600, 63), 'float32',
                                   '791c9620f125ac9ab83cafd229b5bd9007f7474acfa32ed66c80dd10326f464b'),
    # DSM band; a two-band (DSM, intensity) channel-first copy is reduced to band 0, as dataset_epg.py does
    ('Trento', 'LiDAR.mat', 'LiDAR'): ((166, 600), 'float32',
                                       '5098d2a33d12d3174f0ba288cc6adf6c106b40dd7be68e51b1a0209318639d8f'),
    ('Trento', 'gt.mat', 'gt'): ((166, 600), 'uint8',
                                 'c48414fa144f479131a9a371fedadc0fe851c458293e37a6c0f30e8c96306c1b'),
    ('Trento', 'TRLabel.mat', 'TRLabel'): ((166, 600), 'uint8',
                                           '580cd414643db6fcb459a99b8df24d01e74a4fa67518837f1886188ddbe80948'),
    ('Trento', 'TSLabel.mat', 'TSLabel'): ((166, 600), 'uint8',
                                           '9035f5e1557f6d76a7e598eceb8cb70cd1ba22804b79ab86dfcc9d5dec7c717a'),
}


def digest(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get('PGPL_DATA_ROOT', S1 / 'data'))
    print(f'data root: {root}')
    bad = 0
    for (folder, name, var), (shape, dtype, sha) in EXPECTED.items():
        path = root / folder / name
        if not path.is_file():
            print(f'MISSING   {folder}/{name}')
            bad += 1
            continue
        a = sio.loadmat(path)[var]
        if folder == 'Trento' and var == 'LiDAR' and a.ndim == 3 and a.shape[0] in (1, 2):
            a = a[0]
        ok = tuple(a.shape) == shape and str(a.dtype) == dtype and digest(a) == sha
        bad += not ok
        print(f"{'OK' if ok else 'DIFFERENT':9s} {folder}/{name} {tuple(a.shape)} {a.dtype}")
    checked = absent = 0
    for meta_path in sorted((S1 / 'protocols').glob('*/split_*/metadata.json')):
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        for kind in ('support', 'test'):
            mask_path = meta_path.parent / f'{kind}_mask.mat'
            if not mask_path.is_file():
                absent += 1
                continue
            checked += 1
            if digest(sio.loadmat(mask_path)[f'{kind}_mask']) != meta[f'{kind}_mask_sha256']:
                bad += 1
                print(f'DIFFERENT {meta_path.parent.relative_to(S1)}/{kind}_mask.mat')
    print(f'split masks: {checked} checked, {absent} not generated yet')
    print('all present arrays match' if bad == 0 else f'{bad} problem(s)')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
