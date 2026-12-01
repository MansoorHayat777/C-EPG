"""Classical baselines for the comparison table (reviewer comment 2.8), CPU only.

SVM (RBF kernel) and Random Forest (500 trees) trained on the labeled seeds of each split of the main
comparison protocol (MUUFL confirmation splits; Trento splits), evaluated on the held-out test pixels.
Features per pixel: the z-scored HSI and LiDAR values and their 5x5 neighborhood mean (statistics from
non-test pixels of the split). No hyperparameter is tuned: two to five labeled pixels per class leave no
validation data, so library defaults are used (SVC C=1, gamma='scale'; RF max_features='sqrt').
Random Forest uses the model seeds of the network runs (MUUFL 2026, 1337, 3407; Trento 2026); the SVM is
deterministic.

Writes electronics_revision/results/sota/cpu_baselines.csv (one row per split, seed and method).
"""
from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import cohen_kappa_score
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dataset_epg import load_data  # noqa: E402
from generate_seeds import load_seeds_from_json  # noqa: E402

OUT = ROOT / 'electronics_revision' / 'results' / 'sota'
PROTOCOLS = {'MUUFL': ('protocols/MUUFL-Inductive-v1-confirmation', (2026, 1337, 3407)),
             'Trento': ('protocols/Trento-Inductive-v1', (2026,))}


def scene(dataset, split_dir):
    os.environ[f'PGPL_{dataset.upper()}_SPLIT_DIR'] = str(split_dir)
    with contextlib.redirect_stdout(io.StringIO()):
        hsi, lidar, support, test, gt = load_data(dataset)
    lidar = np.asarray(lidar, np.float64)
    if lidar.ndim == 2:
        lidar = lidar[..., None]
    cube = np.concatenate([np.asarray(hsi, np.float64), lidar], 2)
    test_mask = np.asarray(test) != 0
    gt = np.asarray(gt)
    ref = cube[(gt != 0) & ~test_mask]
    mean, sd = ref.mean(0), ref.std(0)
    sd[sd == 0] = 1.0
    z = (cube - mean) / sd
    feat = np.concatenate([z, uniform_filter(z, size=(5, 5, 1), mode='mirror')], 2)
    seeds = load_seeds_from_json(str(split_dir / f'seeds_{dataset.lower()}.json'))
    tr = [(r, c, int(k.split('_')[1])) for k, coords in seeds.items() for r, c in coords]
    tr_rc = np.array([(r, c) for r, c, _ in tr])
    y_tr = np.array([lab for *_, lab in tr])
    assert np.all(gt[tr_rc[:, 0], tr_rc[:, 1]] == y_tr), 'seed labels disagree with the ground truth'
    te_rc = np.argwhere(test_mask)
    return feat[tr_rc[:, 0], tr_rc[:, 1]], y_tr, feat[te_rc[:, 0], te_rc[:, 1]], gt[test_mask]


def metrics(pred, y):
    classes = np.unique(y)
    acc = {int(c): float(np.mean(pred[y == c] == c)) for c in classes}
    return dict(OA=100 * float(np.mean(pred == y)), AA=100 * float(np.mean(list(acc.values()))),
                kappa=100 * float(cohen_kappa_score(y, pred)), classwise=json.dumps(acc))


def main():
    rows = []
    for ds, (proto, seeds) in PROTOCOLS.items():
        manifest = json.loads((ROOT / proto / 'protocol.json').read_text(encoding='utf-8'))
        for item in manifest['splits']:
            split_dir = ROOT / Path(item['directory'].replace('\\', '/'))
            X, y, Xt, yt = scene(ds, split_dir)
            svm = SVC(kernel='rbf', C=1.0, gamma='scale').fit(X, y)
            m_svm = metrics(svm.predict(Xt), yt)
            for seed in seeds:
                rows.append(dict(dataset=ds, split=item['split_seed'], seed=seed, method='SVM', n_train=len(y), **m_svm))
                rf = RandomForestClassifier(n_estimators=500, max_features='sqrt', n_jobs=16, random_state=seed).fit(X, y)
                rows.append(dict(dataset=ds, split=item['split_seed'], seed=seed, method='RF', n_train=len(y),
                                 **metrics(rf.predict(Xt), yt)))
            print(ds, item['split_seed'], 'SVM OA %.2f' % m_svm['OA'], 'RF OA %.2f' % rows[-1]['OA'], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'cpu_baselines.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print('wrote', OUT / 'cpu_baselines.csv')


if __name__ == '__main__':
    main()
