"""CPU-only generality experiments (pre-registered in analysis_plans/GENERALITY_PLAN.md).

E1  learner swap: cached EPG pools (every selector in every cached folder, plus the three
    label-blind budget controls recomputed in memory) -> RandomForest (seeds 0,1,2) and RBF-SVM.
E2  generator swap: seeds-only RandomForest probabilities as claims (p_k >= 2/K, cost 1 - p_k)
    -> the same selection rules (selectors/common.py) -> RandomForest (seeds 0,1,2).

Read-only use of dataset_epg.load_data, selectors.common.select_pseudolabels and
build_budget_controls.allocate. Nothing is written outside study_2027/results/generality/.
Resumable: every fit is cached as one JSON keyed by its exact inputs.
"""

from __future__ import annotations

import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '8')

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
from scipy.ndimage import uniform_filter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'study_2027' / 'scripts'))
from study_2027.selectors import select_pseudolabels  # noqa: E402
from build_budget_controls import allocate  # noqa: E402

OUT = ROOT / 'study_2027'
GEN = OUT / 'results' / 'generality'
FITS = GEN / 'fits'
RUNS = GEN / 'runs'
E2DIR = GEN / 'e2_pools'
N_JOBS = 8
FEATURE_VERSION = 'z_all_pixels+mean5x5_mirror_v1'
RF_SEEDS = (0, 1, 2)
DATASETS = ('MUUFL', 'Trento', 'Houston')
ORIGINAL_SPLITS = (42, 123, 2021, 3407, 9999)
CONF_SPLITS = (16180, 27182, 31415, 57721, 86753)
E2_RHOS = (0.05, 0.10)
RULES = ('independent', 'post_admission_min_score', 'pre_admission_competitive',
         'class_count_matched_independent', 'count_matched_score', 'conflict_removal_only',
         'quota_preserving_competitive', 'fixed_ids_independent_labels')
BUDGET_RULES = ('budget_proportional', 'budget_uniform', 'budget_uncontested')
# E1 folders fixed by the plan (suite, dataset, rhos, splits).
E1_CELLS = [('original', 'MUUFL', (0.05, 0.10, 0.15, 0.20), ORIGINAL_SPLITS),
            ('original', 'Trento', (0.05, 0.10), ORIGINAL_SPLITS),
            ('original', 'Houston', (0.05, 0.10), ORIGINAL_SPLITS),
            ('confirmation', 'MUUFL', (0.10,), CONF_SPLITS),
            ('raw_data', 'MUUFL', (0.10,), ORIGINAL_SPLITS),
            ('raw_data', 'Trento', (0.05, 0.10), ORIGINAL_SPLITS)]
E2_CELLS = [('original', ds, ORIGINAL_SPLITS) for ds in DATASETS] + [
    ('confirmation', 'MUUFL', CONF_SPLITS)] + [('raw_data', ds, ORIGINAL_SPLITS) for ds in DATASETS]


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def cache_dir(dataset, split, rho, suite):
    # Same layout as selector_cache_dir() in run_critical_experiments.py.
    base = OUT / 'results' / 'selector_only' if suite == 'original' else (
        OUT / 'results' / 'extensions' / suite / 'selector_only')
    return base / dataset / f'split_{split}' / f'rho_{rho:.3f}'


def protocol_dir(dataset, suite, split):
    name = f'{dataset}-Inductive-v1' + ('-confirmation' if suite == 'confirmation' else '')
    return ROOT / 'protocols' / name / f'split_{split}'


# ----------------------------------------------------------------------------- data
_DATA = {}
_FEAT = {}


def load_split(dataset, suite, split):
    key = (dataset, suite == 'confirmation', split)
    if key in _DATA:
        return _DATA[key]
    from dataset_epg import load_data  # read-only import (imports torch on CPU)
    pdir = protocol_dir(dataset, suite, split)
    os.environ[f'PGPL_{dataset.upper()}_SPLIT_DIR'] = str(pdir)
    hsi, lidar, support, test, gt = load_data(dataset)
    gt = np.asarray(gt, dtype=np.int64).copy()
    gt[gt < 0] = 0
    if lidar.ndim == 2:
        lidar = lidar[..., None]
    H, W = gt.shape
    test_mask = np.asarray(test) != 0
    seeds = json.loads((pdir / f'seeds_{dataset.lower()}.json').read_text(encoding='utf-8'))
    seed_ids, seed_labels = [], []
    for key_c, coords in seeds.items():
        for r, c in coords:
            seed_ids.append(int(r) * W + int(c))
            seed_labels.append(int(key_c.split('_')[1]))
    order = np.argsort(seed_ids)
    seed_ids = np.asarray(seed_ids, dtype=np.int64)[order]
    seed_labels = np.asarray(seed_labels, dtype=np.int64)[order]
    if np.any(test_mask.ravel()[seed_ids]):
        raise AssertionError('seed on test pixel')
    test_ids = np.flatnonzero(test_mask.ravel())
    test_labels = gt.ravel()[test_ids]
    if np.any(test_labels == 0):
        raise AssertionError('unlabelled test pixel')
    raw_valid = (np.all(np.isfinite(hsi), axis=2) & np.all(np.isfinite(lidar), axis=2)
                 & (np.linalg.norm(hsi, axis=2) > 0))
    if dataset not in _FEAT:
        _FEAT[dataset] = make_features(hsi, lidar)
    out = dict(dataset=dataset, protocol=str(pdir.relative_to(ROOT).as_posix()), H=H, W=W, gt=gt,
               test_mask=test_mask, test_ids=test_ids, test_labels=test_labels,
               seed_ids=seed_ids, seed_labels=seed_labels, raw_valid=raw_valid)
    _DATA.clear()  # keep one split in memory
    _DATA[key] = out
    return out


def make_features(hsi, lidar):
    t = time.perf_counter()
    cube = np.concatenate([np.asarray(hsi, dtype=np.float64),
                           np.asarray(lidar, dtype=np.float64)], axis=2)
    flat = cube.reshape(-1, cube.shape[2])
    mean = flat.mean(axis=0)
    sd = flat.std(axis=0)
    sd[sd == 0] = 1.0
    z = (cube - mean) / sd
    win = uniform_filter(z, size=(5, 5, 1), mode='mirror')
    feat = np.concatenate([z, win], axis=2).reshape(-1, 2 * cube.shape[2]).astype(np.float32)
    log(f'features {feat.shape} in {time.perf_counter() - t:.1f}s')
    return feat


# ----------------------------------------------------------------------------- learners
def arr_hash(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def make_learner(learner, seed):
    if learner == 'RF':
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=500, max_features='sqrt', n_jobs=N_JOBS,
                                      random_state=seed)
    if learner == 'SVM':
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        return make_pipeline(StandardScaler(), SVC(kernel='rbf', C=100, gamma='scale'))
    raise ValueError(learner)


def metrics(pred, y):
    oa = float(np.mean(pred == y))
    aa = float(np.mean([np.mean(pred[y == c] == c) for c in np.unique(y)]))
    return oa, aa


def fit_eval(data, train_ids, train_labels, learner, seed):
    """Cached fit: returns dict with OA/AA and timings."""
    feat = _FEAT[data['dataset']]
    key = hashlib.sha256(json.dumps({
        'features': FEATURE_VERSION, 'dataset': data['dataset'], 'protocol': data['protocol'],
        'train': arr_hash(train_ids.astype(np.int64), train_labels.astype(np.int64)),
        'learner': learner, 'seed': seed}, sort_keys=True).encode()).hexdigest()[:32]
    path = FITS / f'{key}.json'
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    model = make_learner(learner, seed)
    t0 = time.perf_counter()
    model.fit(feat[train_ids], train_labels)
    t1 = time.perf_counter()
    pred = model.predict(feat[data['test_ids']])
    t2 = time.perf_counter()
    oa, aa = metrics(pred, data['test_labels'])
    rec = {'fit_key': key, 'OA': oa, 'AA': aa, 'fit_s': t1 - t0, 'predict_s': t2 - t1,
           'n_train': int(len(train_ids)), 'n_test': int(len(data['test_ids']))}
    path.write_text(json.dumps(rec), encoding='utf-8')
    return rec


def purity(data, ids, labels):
    if len(ids) == 0:
        return {'pool_purity': None, 'gt_labelled_share': None}
    truth = data['gt'].ravel()[ids]
    lab = truth != 0
    return {'pool_purity': float(np.mean(truth[lab] == labels[lab])) if lab.any() else None,
            'gt_labelled_share': float(np.mean(lab))}


def record(exp, suite, data, split, rho, method, ids, labels, learners, extra=None):
    folder = RUNS / exp / suite / data['dataset'] / f'split_{split}' / f'rho_{rho}'
    folder.mkdir(parents=True, exist_ok=True)
    tr_ids = np.concatenate([data['seed_ids'], ids]).astype(np.int64)
    tr_lab = np.concatenate([data['seed_labels'], labels]).astype(np.int64)
    if len(np.unique(tr_ids)) != len(tr_ids):
        raise AssertionError('duplicate training pixel')
    if np.any(data['test_mask'].ravel()[tr_ids]):
        raise AssertionError('test pixel in training set')
    pur = purity(data, ids, labels)
    for learner, seed in learners:
        out = folder / f'{method}__{learner}_s{seed}.json'
        if out.exists():
            continue
        res = fit_eval(data, tr_ids, tr_lab, learner, seed)
        row = {'experiment': exp, 'suite': suite, 'dataset': data['dataset'], 'split': split,
               'rho': rho, 'method': method, 'learner': learner, 'learner_seed': seed,
               'pool_size': int(len(ids)), 'pool_hash': arr_hash(ids, labels)[:16], **pur,
               **res, **(extra or {})}
        out.write_text(json.dumps(row), encoding='utf-8')


# ----------------------------------------------------------------------------- selection
def budget_controls(ids, classes, scores, budgets, total):
    """In-memory replica of build_budget_controls.build() (no files written)."""
    args = (ids, classes, scores, np.ones(len(ids), dtype=bool), budgets)
    post = select_pseudolabels(*args, 'post_admission_min_score')
    class_ids = sorted(budgets)
    caps = np.array([post['class_counts'].get(c, 0) for c in class_ids])
    pairs = np.unique(np.stack([ids, classes], axis=1), axis=0)
    uid, inv, cnt = np.unique(pairs[:, 0], return_inverse=True, return_counts=True)
    single = cnt[inv] == 1
    uncontested = np.array([int(np.sum(single & (pairs[:, 1] == c))) for c in class_ids])
    weights = {'budget_proportional': caps, 'budget_uniform': (caps > 0).astype(float),
               'budget_uncontested': uncontested}
    out = {}
    for rule in BUDGET_RULES:
        b = allocate(weights[rule], caps, total)
        target = {c: int(v) for c, v in zip(class_ids, b)}
        sel = select_pseudolabels(*args, 'class_count_matched_independent',
                                  config={'target_class_counts': target})
        out[f'{rule}_independent'] = (sel['selected_ids'], sel['selected_labels'],
                                      {'budget': target, 'shortfall': total - len(sel['selected_ids'])})
    return out


def apply_rules(ids, classes, scores, budgets):
    """All pre-registered rules with run_selector_analysis.py configurations."""
    args = (ids, classes, scores, np.ones(len(ids), dtype=bool), budgets)
    comp = select_pseudolabels(*args, 'pre_admission_competitive')
    total = len(comp['selected_ids'])
    pools, info = {}, {'conflicts': comp['conflict_counts'],
                       'eligible_pairs': comp['metadata']['eligible_pairs'],
                       'unique_eligible_samples': comp['metadata']['unique_eligible_samples']}
    for method in RULES:
        config = {}
        if method == 'count_matched_score':
            config['target_count'] = total
        if method == 'fixed_ids_independent_labels':
            config['target_ids'] = comp['selected_ids']
        if method == 'class_count_matched_independent':
            config['target_class_counts'] = comp['class_counts']
        try:
            out = comp if method == 'pre_admission_competitive' else select_pseudolabels(
                *args, method, config=config)
        except ValueError as e:
            if 'Fixed IDs must be unique' in str(e) or 'Target per-class count is infeasible' in str(e):
                info[f'{method}_infeasible'] = str(e)
                continue
            raise
        pools[method] = (out['selected_ids'], out['selected_labels'])
    for name, (i, l, meta) in budget_controls(ids, classes, scores, budgets, total).items():
        pools[name] = (i, l)
        info[name] = meta
    return pools, info


def verify_equivalence():
    """Reproduce cached EPG selection files from candidate_scores.npz with apply_rules."""
    rows, n_cells_ok = [], 0
    for suite, ds, rhos, splits in E1_CELLS:
        for rho in rhos:
            for split in splits:
                folder = cache_dir(ds, split, rho, suite)
                cache = np.load(folder / 'candidate_scores.npz')
                budgets = {int(c): rho for c in cache['class_ids']}
                pools, _ = apply_rules(cache['candidate_ids'].astype(np.int64),
                                       cache['candidate_class_ids'].astype(np.int64),
                                       cache['reliability_scores'].astype(np.float64), budgets)
                checked, mismatched, missing_here = [], [], []
                for f in sorted(folder.glob('*_selection.npz')):
                    m = f.name[:-len('_selection.npz')]
                    if m not in pools:
                        continue
                    z = np.load(f)
                    ok = (np.array_equal(z['selected_ids'], pools[m][0])
                          and np.array_equal(z['selected_labels'], pools[m][1]))
                    (checked if ok else mismatched).append(m)
                for m in pools:
                    if not (folder / f'{m}_selection.npz').exists():
                        missing_here.append(m)
                rows.append({'suite': suite, 'dataset': ds, 'rho': rho, 'split': split,
                             'matched': checked, 'mismatched': mismatched,
                             'not_cached': missing_here})
                n_cells_ok += (not mismatched and len(checked) > 0)
                log(f'equiv {suite} {ds} rho{rho} s{split}: {len(checked)} match, '
                    f'{len(mismatched)} mismatch {mismatched}, not cached {missing_here}')
    summary = {'cells': len(rows), 'cells_all_matched': n_cells_ok,
               'files_matched': sum(len(r['matched']) for r in rows),
               'files_mismatched': sum(len(r['mismatched']) for r in rows), 'rows': rows}
    (GEN / 'equivalence.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    log(f"equivalence: {summary['cells_all_matched']}/{summary['cells']} cells, "
        f"{summary['files_matched']} files matched, {summary['files_mismatched']} mismatched")
    if summary['files_mismatched']:
        raise AssertionError('selection wrapper does not reproduce cached EPG selections')


# ----------------------------------------------------------------------------- experiments
def learners_e1():
    return [('RF', s) for s in RF_SEEDS] + [('SVM', 0)]


def run_e1():
    for suite, ds, rhos, splits in E1_CELLS:
        for split in splits:
            data = load_split(ds, suite, split)
            for rho in rhos:
                folder = cache_dir(ds, split, rho, suite)
                t = time.perf_counter()
                cache = np.load(folder / 'candidate_scores.npz')
                ids = cache['candidate_ids'].astype(np.int64)
                classes = cache['candidate_class_ids'].astype(np.int64)
                scores = cache['reliability_scores'].astype(np.float64)
                budgets = {int(c): rho for c in cache['class_ids']}
                pools = {}
                for f in sorted(folder.glob('*_selection.npz')):
                    z = np.load(f)
                    pools[f.name[:-len('_selection.npz')]] = (z['selected_ids'].astype(np.int64),
                                                              z['selected_labels'].astype(np.int64))
                total = len(pools['pre_admission_competitive'][0])
                for name, (i, l, meta) in budget_controls(ids, classes, scores, budgets, total).items():
                    if name in pools and not (np.array_equal(pools[name][0], i)
                                              and np.array_equal(pools[name][1], l)):
                        raise AssertionError(f'budget control differs from cached file: {folder}/{name}')
                    pools[name] = (i, l)
                pools['seeds_only'] = (np.zeros(0, np.int64), np.zeros(0, np.int64))
                for method, (i, l) in sorted(pools.items()):
                    record('E1', suite, data, split, rho, method, i, l, learners_e1())
                log(f'E1 {suite} {ds} s{split} rho{rho}: {len(pools)} pools in {time.perf_counter() - t:.0f}s')


def run_e2(only_suites=None):
    from sklearn.ensemble import RandomForestClassifier  # noqa: F401
    for suite, ds, splits in E2_CELLS:
        if only_suites and suite not in only_suites:
            continue
        for split in splits:
            data = load_split(ds, suite, split)
            t = time.perf_counter()
            outdir = E2DIR / suite / ds / f'split_{split}'
            outdir.mkdir(parents=True, exist_ok=True)
            seed_mask = np.zeros(data['H'] * data['W'], dtype=bool)
            seed_mask[data['seed_ids']] = True
            base = (data['gt'].ravel() != 0) if suite != 'raw_data' else data['raw_valid'].ravel()
            domain = np.flatnonzero(base & ~data['test_mask'].ravel() & ~seed_mask)
            claims_path = outdir / 'claims.npz'
            if claims_path.exists():
                z = np.load(claims_path)
                ids, classes, scores = z['candidate_ids'], z['candidate_class_ids'], z['reliability_scores']
                K = int(z['K'])
                if not np.array_equal(z['domain'], domain):
                    raise AssertionError('E2 domain changed')
            else:
                gen = make_learner('RF', 0)
                feat = _FEAT[ds]
                gen.fit(feat[data['seed_ids']], data['seed_labels'])
                proba = gen.predict_proba(feat[domain])
                K = len(gen.classes_)
                ids_l, cls_l, sc_l = [], [], []
                for j, k in enumerate(gen.classes_):
                    hit = proba[:, j] >= 2.0 / K
                    ids_l.append(domain[hit]); cls_l.append(np.full(int(hit.sum()), int(k), np.int64))
                    sc_l.append(1.0 - proba[hit, j].astype(np.float64))
                ids, classes, scores = (np.concatenate(ids_l).astype(np.int64),
                                        np.concatenate(cls_l), np.concatenate(sc_l))
                np.savez_compressed(claims_path, candidate_ids=ids, candidate_class_ids=classes,
                                    reliability_scores=scores, K=K, domain=domain)
            claimed_classes = sorted(int(c) for c in np.unique(classes))
            # Seeds-only reference (L1).
            seeds_only = (np.zeros(0, np.int64), np.zeros(0, np.int64))
            for rho in E2_RHOS:
                budgets = {c: rho for c in claimed_classes}
                sel_path = outdir / f'rho_{rho:.3f}_pools.npz'
                info_path = outdir / f'rho_{rho:.3f}_info.json'
                if sel_path.exists():
                    z = np.load(sel_path)
                    names = json.loads(info_path.read_text(encoding='utf-8'))['methods']
                    pools = {m: (z[f'{m}__ids'], z[f'{m}__labels']) for m in names}
                else:
                    ts = time.perf_counter()
                    pools, info = apply_rules(ids, classes, scores, budgets)
                    info['selector_s'] = time.perf_counter() - ts
                    info['methods'] = sorted(pools)
                    info['K'] = K
                    info['domain_size'] = int(len(domain))
                    info['claimed_pixels'] = int(len(np.unique(ids)))
                    info['claim_pairs'] = int(len(ids))
                    info['claimed_classes'] = claimed_classes
                    np.savez_compressed(sel_path, **{f'{m}__ids': p[0] for m, p in pools.items()},
                                        **{f'{m}__labels': p[1] for m, p in pools.items()})
                    info_path.write_text(json.dumps(info, indent=1, default=str), encoding='utf-8')
                pools['seeds_only'] = seeds_only
                for method, (i, l) in sorted(pools.items()):
                    record('E2', suite, data, split, rho, method, i.astype(np.int64),
                           l.astype(np.int64), [('RF', s) for s in RF_SEEDS])
            log(f'E2 {suite} {ds} s{split}: domain {len(domain)}, claims {len(ids)} '
                f'in {time.perf_counter() - t:.0f}s')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', default='verify,e1,e2')
    parser.add_argument('--e2-suites', default='')
    args = parser.parse_args()
    for d in (FITS, RUNS, E2DIR):
        d.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    steps = args.steps.split(',')
    if 'verify' in steps:
        verify_equivalence()
    if 'e1' in steps:
        run_e1()
    if 'e2' in steps:
        run_e2([s for s in args.e2_suites.split(',') if s] or None)
    log(f'done in {(time.perf_counter() - started) / 60:.1f} min')


if __name__ == '__main__':
    main()
