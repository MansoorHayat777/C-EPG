"""Build candidate-cost caches for the lambda sweep (run G2), CPU only.

For every dataset, development split and lambda, writes
  electronics_revision/caches/<Dataset>/split_<s>/rho_0.100/lam_<tag>/
      candidate_scores.npz                     (same keys/order as epg_module's cache)
      independent_selection.npz                (expected pool, used to validate the GPU run)
      pre_admission_competitive_selection.npz
      input_hashes.json
Gates do not depend on lambda, so the candidate set is identical across lambda; only the
costs change. Costs come from cpu_reviewer_analyses.build_pairs, which reproduces
epg_module.epg_sample_selection bit for bit. As a guard, the default lambda (0.04) is also
built and must equal the archived cache in study_2027/results/selector_only exactly;
the script aborts otherwise. Read-only outside electronics_revision/caches.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cpu_reviewer_analyses import load_scene, build_pairs  # noqa: E402
from study_2027.selectors import select_pseudolabels  # noqa: E402

CACHES = ROOT / 'electronics_revision' / 'caches'
RHO = 0.10
METHODS = ('independent', 'pre_admission_competitive')


def lam_tag(lam):
    return 'inf' if math.isinf(lam) else f'{lam:g}'.replace('.', 'p')


def cache_dir(dataset, split, lam):
    return CACHES / dataset / f'split_{split}' / f'rho_{RHO:.3f}' / f'lam_{lam_tag(lam)}'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def archived_cache(dataset, split):
    return (ROOT / 'study_2027' / 'results' / 'selector_only' / dataset / f'split_{split}'
            / f'rho_{RHO:.3f}' / 'candidate_scores.npz')


def write(dataset, split, lam, sc, classes):
    folder = cache_dir(dataset, split, lam)
    folder.mkdir(parents=True, exist_ok=True)
    ids, cls, scr = build_pairs(sc, lam=lam)[:3]
    arrays = dict(candidate_ids=ids.astype(np.int64), candidate_class_ids=cls.astype(np.int64),
                  reliability_scores=scr.astype(np.float64),
                  class_ids=np.array(classes, dtype=np.int64), topk_per_class=np.array(RHO))
    path = folder / 'candidate_scores.npz'
    if path.exists():
        old = np.load(path)
        if not all(np.array_equal(old[k], v) for k, v in arrays.items()):
            raise RuntimeError(f'Existing cache differs from a fresh build: {path}')
    else:
        np.savez_compressed(path, **arrays)
    out = {'candidate_scores': sha256(path), 'lambda': lam, 'rho': RHO, 'pairs': int(len(ids))}
    for m in METHODS:
        sel = select_pseudolabels(ids, cls, scr, np.ones(len(ids), bool), {int(c): RHO for c in classes}, m)
        spath = folder / f'{m}_selection.npz'
        if spath.exists():
            old = np.load(spath)
            if not (np.array_equal(old['selected_ids'], sel['selected_ids'])
                    and np.array_equal(old['selected_labels'], sel['selected_labels'])):
                raise RuntimeError(f'Existing selection differs from a fresh build: {spath}')
        else:
            np.savez_compressed(spath, selected_ids=sel['selected_ids'],
                                selected_labels=sel['selected_labels'],
                                selected_scores=sel['selected_scores'])
        truth = sc['gt'].ravel()[sel['selected_ids']]
        out[m] = {'pool_size': int(len(sel['selected_ids'])),
                  'purity': float(np.mean(truth == sel['selected_labels'])),
                  'sha256': sha256(spath)}
    (folder / 'input_hashes.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    return folder, arrays


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default='MUUFL,Trento')
    ap.add_argument('--splits', default='42,123,2021,3407,9999')
    ap.add_argument('--lambdas', default='0.01,0.25,1.0')
    a = ap.parse_args()
    lams = sorted({float(x) for x in a.lambdas.split(',')} | {0.04})
    for ds in a.datasets.split(','):
        for sp in map(int, a.splits.split(',')):
            sc = load_scene(ds, sp)
            classes = sorted(sc['per_class'])
            for lam in lams:
                folder, arrays = write(ds, sp, lam, sc, classes)
                if lam == 0.04:
                    arch = np.load(archived_cache(ds, sp))
                    for k in ('candidate_ids', 'candidate_class_ids', 'reliability_scores', 'class_ids'):
                        if not np.array_equal(arch[k], arrays[k]):
                            raise SystemExit(f'ABORT: default-lambda cache differs from archive in {k}: {ds} split {sp}')
                    if not np.isclose(float(arch['topk_per_class']), RHO):
                        raise SystemExit(f'ABORT: archived cache budget differs: {ds} split {sp}')
                info = json.loads((folder / 'input_hashes.json').read_text(encoding='utf-8'))
                print(f'{ds} split {sp} lambda {lam_tag(lam):>5}: {info["pairs"]} pairs; '
                      f'indep {info["independent"]["pool_size"]} ({100 * info["independent"]["purity"]:.1f}%), '
                      f'comp {info["pre_admission_competitive"]["pool_size"]} '
                      f'({100 * info["pre_admission_competitive"]["purity"]:.1f}%)', flush=True)
    print('Lambda caches built; default-lambda caches equal the archive.')


if __name__ == '__main__':
    main()
