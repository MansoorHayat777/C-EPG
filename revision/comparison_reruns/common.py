"""Shared protocol harness for re-running published HSI-LiDAR methods under the evaluation protocol of the
C-EPG comparison (Table 9, panel a; reviewer comment 2.8).

Every method receives exactly what PGPL and C-EPG receive in the main comparison:
  * the labeled seeds of the split (2 per class on MUUFL, 5 per class on Trento) with their labels;
  * the unlabeled support domain U = support-mask pixels minus the seeds, as coordinates only (its labels are
    never passed to a method; semi-supervised methods may use these pixels without labels);
  * the full HSI and LiDAR rasters (test pixels may appear inside spatial patches, as in the main comparison,
    but their labels are never used and they are never training instances);
and is scored on the test pixels of the split with the metrics of scripts/sota_cpu_baselines.py
(OA, AA over the classes present in the test set, Cohen's kappa; all x100).

Protocols (the same splits and model seeds as the PGPL and C-EPG runs of Table 9):
  MUUFL  protocols/MUUFL-Inductive-v1-confirmation, splits 31415 27182 16180 57721 86753, model seeds 2026 1337 3407
  Trento protocols/Trento-Inductive-v1,              splits 42 123 2021 3407 9999,           model seed 2026
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from dataset_epg import load_data  # noqa: E402
from generate_seeds import load_seeds_from_json  # noqa: E402

RESULTS = ROOT / 'electronics_revision' / 'results' / 'sota' / 'networks'
PROTOCOLS = {
    'MUUFL': dict(protocol='protocols/MUUFL-Inductive-v1-confirmation', model_seeds=(2026, 1337, 3407), pgpl_patch=9),
    'Trento': dict(protocol='protocols/Trento-Inductive-v1', model_seeds=(2026,), pgpl_patch=7),
}


@dataclass
class Split:
    dataset: str
    split_seed: int
    split_dir: Path
    hsi: np.ndarray        # (H, W, B) float32, as released (no normalization)
    lidar: np.ndarray      # (H, W, C) float32, as released
    n_classes: int
    seeds_rc: np.ndarray   # (n_seed, 2) int
    seeds_y: np.ndarray    # (n_seed,) labels 1..K
    unl_rc: np.ndarray     # (n_unl, 2) int, support pixels minus seeds (labels withheld)
    test_rc: np.ndarray    # (n_test, 2) int
    test_y: np.ndarray     # (n_test,) labels 1..K  (used ONLY by score())
    support_sha256: str
    test_sha256: str

    @property
    def nontest_mask(self) -> np.ndarray:
        """Pixels that may be used for unsupervised statistics (normalization, PCA): everything except test pixels."""
        m = np.ones(self.hsi.shape[:2], bool)
        m[self.test_rc[:, 0], self.test_rc[:, 1]] = False
        return m


def _sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def load_split(dataset: str, split_dir: Path, split_seed: int) -> Split:
    os.environ[f'PGPL_{dataset.upper()}_SPLIT_DIR'] = str(split_dir)
    with contextlib.redirect_stdout(io.StringIO()):
        hsi, lidar, support, test, gt = load_data(dataset)
    hsi = np.asarray(hsi, np.float32)
    lidar = np.asarray(lidar, np.float32)
    if lidar.ndim == 2:
        lidar = lidar[..., None]
    support, test, gt = np.asarray(support), np.asarray(test), np.asarray(gt)
    seeds = load_seeds_from_json(str(split_dir / f'seeds_{dataset.lower()}.json'))
    tr = sorted((int(k.split('_')[1]), int(r), int(c)) for k, coords in seeds.items() for r, c in coords)
    seeds_rc = np.array([(r, c) for _, r, c in tr], int)
    seeds_y = np.array([k for k, _, _ in tr], int)
    assert np.all(gt[seeds_rc[:, 0], seeds_rc[:, 1]] == seeds_y), 'seed labels disagree with the ground truth'
    assert np.all(support[seeds_rc[:, 0], seeds_rc[:, 1]] != 0), 'a seed lies outside the support domain'
    assert not np.any((support != 0) & (test != 0)), 'support and test overlap'
    unl = support != 0
    unl[seeds_rc[:, 0], seeds_rc[:, 1]] = False
    test_rc = np.argwhere(test != 0)
    test_y = gt[test_rc[:, 0], test_rc[:, 1]].astype(int)
    assert np.all(test_y > 0)
    k = int(gt.max())
    assert set(np.unique(seeds_y)) == set(range(1, k + 1)), 'every class needs seeds'
    return Split(dataset, split_seed, split_dir, hsi, lidar, k, seeds_rc, seeds_y, np.argwhere(unl), test_rc, test_y,
                 _sha(support != 0), _sha(test != 0))


def protocol_runs(dataset: str):
    """Yield (split_seed, split_dir, model_seed) for every run of the protocol, in the order of protocol.json."""
    p = PROTOCOLS[dataset]
    manifest = json.loads((ROOT / p['protocol'] / 'protocol.json').read_text(encoding='utf-8'))
    for item in manifest['splits']:
        split_dir = ROOT / Path(item['directory'].replace('\\', '/'))
        for seed in p['model_seeds']:
            yield int(item['split_seed']), split_dir, seed


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def score(pred: np.ndarray, split: Split) -> dict:
    """OA, AA and kappa (x100) on the test pixels; pred holds labels 1..K in the order of split.test_rc."""
    from sklearn.metrics import cohen_kappa_score
    pred = np.asarray(pred).astype(int).ravel()
    y = split.test_y
    assert pred.shape == y.shape, (pred.shape, y.shape)
    classes = np.unique(y)
    acc = {int(c): float(np.mean(pred[y == c] == c)) for c in classes}
    return dict(OA=100 * float(np.mean(pred == y)), AA=100 * float(np.mean(list(acc.values()))),
                kappa=100 * float(cohen_kappa_score(y, pred)), classwise=acc)


# ---------------------------------------------------------------- patch utilities (methods choose their own options)
def pad_cube(cube: np.ndarray, half: int, mode: str = 'constant') -> np.ndarray:
    """mode: 'constant' (zero padding, as PGPL), 'reflect' or 'symmetric' (as in several official codes)."""
    return np.pad(cube, ((half, half), (half, half), (0, 0)), mode=mode)


def extract_patches(cube: np.ndarray, rc: np.ndarray, size: int, mode: str = 'constant') -> np.ndarray:
    """(N, size, size, C) patches centred on rc (odd size), from a padded copy of cube."""
    assert size % 2 == 1
    half = size // 2
    p = pad_cube(cube, half, mode)
    out = np.empty((len(rc), size, size, cube.shape[2]), cube.dtype)
    for i, (r, c) in enumerate(rc):
        out[i] = p[r:r + size, c:c + size]
    return out


def minmax_per_band(cube: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    ref = cube[mask] if mask is not None else cube.reshape(-1, cube.shape[2])
    lo, hi = ref.min(0), ref.max(0)
    return ((cube - lo) / np.where(hi > lo, hi - lo, 1)).astype(np.float32)


def zscore_per_band(cube: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    ref = cube[mask] if mask is not None else cube.reshape(-1, cube.shape[2])
    mu, sd = ref.mean(0), ref.std(0)
    return ((cube - mu) / np.where(sd > 0, sd, 1)).astype(np.float32)


def run_path(method: str, dataset: str, split_seed: int, model_seed: int) -> Path:
    return RESULTS / method / f'{dataset}_split{split_seed}_m{model_seed}.json'
