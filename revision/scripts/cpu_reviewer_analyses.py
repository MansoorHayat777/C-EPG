"""CPU-only analyses requested by the MDPI Electronics reviewers (received 2026-12-01).

  R1.1  tie-breaking: exact-tie counts; alternative tie rules applied to exact and
        epsilon-near ties (epsilon = quantiles of the contested cost-margin distribution)
  R1.2  class-wise distribution of contested instances before admission (won/lost per class)
        and imbalance of the admitted pools
  R1.3  lambda (modality weight) sensitivity of independent vs competitive pools
  R3.4  joint (single-seed) multimodal reference instead of independent per-modality minima
  R3.5  class-dependent cost normalisation (label-free, from each class's candidate costs)

Costs are recomputed from the raw data with the exact operations of
epg_module.epg_sample_selection and checked against the archived candidate caches
(study_2027/results/selector_only/...); the script aborts if they differ.
Accuracy proxy: Random Forest (500 trees, seeds 0-2) trained on the initial pool only, the
same learner/features as study_2027/scripts/run_generality_cpu.py. Ground truth is used
for purity and test accuracy only.

Read-only on data/, protocols/ and study_2027/. Writes only to electronics_revision/results/.
Resumable: RF fits are cached by the hash of (dataset, split, train ids, labels, seed).
"""

from __future__ import annotations

import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '8')

import argparse
import contextlib
import csv
import hashlib
import io
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
from scipy.ndimage import uniform_filter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from config_epg import get_epg_config  # noqa: E402
from dataset_epg import load_data  # noqa: E402
from epg_module import (compute_normalization_stats, normalize_with_stats,  # noqa: E402
                        build_epg_unit_vectors, compute_sam_matrix)
from generate_seeds import load_seeds_from_json  # noqa: E402
from study_2027.selectors import select_pseudolabels  # noqa: E402

OUT = ROOT / 'electronics_revision' / 'results'
FITS = OUT / 'rf_fits'
SPLITS = (42, 123, 2021, 3407, 9999)
RHOS = (0.05, 0.10)
RF_SEEDS = (0, 1, 2)
LAMBDAS = (0.0, 0.01, 0.04, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0, math.inf)
TIE_QUANTILES = (0.0, 0.01, 0.05, 0.10, 0.25)
TIE_RULES = ('smaller_index', 'larger_index', 'random', 'secondary_sam', 'abstain')
N_JOBS = 16


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


# ----------------------------------------------------------------------------- scene
def load_scene(dataset, split):
    split_dir = ROOT / 'protocols' / f'{dataset}-Inductive-v1' / f'split_{split}'
    os.environ[f'PGPL_{dataset.upper()}_SPLIT_DIR'] = str(split_dir)
    with contextlib.redirect_stdout(io.StringIO()):
        hsi, lidar, support, test, gt = load_data(dataset)
    gt = np.asarray(gt)
    valid = gt != 0
    support_mask, test_mask = support != 0, test != 0
    assert not np.any(support_mask & test_mask)
    seeds = load_seeds_from_json(str(split_dir / f'seeds_{dataset.lower()}.json'))
    gold = np.zeros_like(valid)
    for coords in seeds.values():
        for r, c in coords:
            assert support_mask[r, c]
            gold[r, c] = True
    cfg = get_epg_config(dataset)
    work = OUT / 'cache' / dataset / f'split_{split}'
    work.mkdir(parents=True, exist_ok=True)
    stats_path = work / 'normalization_stats.json'
    with contextlib.redirect_stdout(io.StringIO()):
        compute_normalization_stats(hsi, lidar, valid & ~test_mask, str(stats_path))
        hsi_n, lidar_n = normalize_with_stats(hsi, lidar, str(stats_path))
    H, W = gt.shape
    lidar_cube = lidar_n[..., None] if lidar_n.ndim == 2 else lidar_n
    lidar_cube = np.asarray(lidar_cube, dtype=np.float32)
    C = lidar_cube.shape[-1]
    X_unit, coords = build_epg_unit_vectors(hsi_n, valid)
    h_all = lidar_cube[valid].reshape(-1, C)
    h_range = float(np.linalg.norm(h_all.max(axis=0) - h_all.min(axis=0)))
    h_range = max(h_range, 1e-6)
    cand_global = valid & ~gold & ~test_mask
    cand_local = cand_global[coords[:, 0], coords[:, 1]]
    pix = coords[:, 0].astype(np.int64) * W + coords[:, 1]
    per_class = {}
    for class_key, seed_coords in seeds.items():
        if len(seed_coords) == 0:
            continue
        class_id = int(class_key.split('_')[1])
        S_c, h_seed = [], []
        for r, c in np.array(seed_coords):
            spectrum = hsi_n[r, c]
            norm = np.linalg.norm(spectrum)
            S_c.append(spectrum / norm if norm > 0 else spectrum)
            h_seed.append(lidar_cube[r, c].reshape(-1))
        S_c = np.array(S_c)
        h_seed = np.array(h_seed, dtype=np.float32)
        sam = compute_sam_matrix(X_unit, S_c)                                    # (N, M)
        hres = np.linalg.norm(h_all[:, None, :] - h_seed[None, :, :], axis=2)    # (N, M)
        per_class[class_id] = (sam, hres)
    seed_ids = np.array(sorted(int(r) * W + int(c) for v in seeds.values() for r, c in v))
    test_ids = np.flatnonzero(test_mask.ravel())
    return dict(dataset=dataset, split=split, cfg=cfg, gt=gt, H=H, W=W, pix=pix,
                cand_local=cand_local, h_range=h_range, per_class=per_class,
                seeds=seeds, test_ids=test_ids, test_labels=gt.ravel()[test_ids],
                support_mask=support_mask)


def build_pairs(sc, lam=None, gate='independent', cost='independent', class_norm=None):
    """Return candidate (ids, classes, scores, sam_best, dh_best) for one cost variant."""
    cfg = sc['cfg']
    lam = cfg['lambda_epg'] if lam is None else lam
    T_sam, T_h, R = cfg['T_sam'], cfg['T_h'], sc['h_range']
    ids, cls, scr, sams, dhs = [], [], [], [], []
    for k, (sam, hres) in sc['per_class'].items():
        sam_best = sam.min(axis=1)
        dh_best = hres.min(axis=1)
        if gate == 'independent':
            passed = (sam_best < T_sam) & (dh_best < T_h)
        elif gate == 'joint':
            passed = np.any((sam < T_sam) & (hres < T_h), axis=1)
        else:
            raise ValueError(gate)
        if cost == 'independent':
            if math.isinf(lam):
                score = dh_best / R
            else:
                score = (sam_best / (np.pi / 2)) + lam * (dh_best / R)
        elif cost == 'joint':
            if math.isinf(lam):
                per_seed = hres / R
            else:
                per_seed = (sam / (np.pi / 2)) + lam * (hres / R)
            if gate == 'joint':  # only seeds that pass both gates may serve as reference
                per_seed = np.where((sam < T_sam) & (hres < T_h), per_seed, np.inf)
            score = per_seed.min(axis=1)
        else:
            raise ValueError(cost)
        sel = np.flatnonzero(sc['cand_local'] & passed)
        ids.append(sc['pix'][sel])
        cls.append(np.full(len(sel), k, dtype=np.int64))
        scr.append(np.asarray(score[sel], dtype=np.float64))
        sams.append(np.asarray(sam_best[sel], dtype=np.float64))
        dhs.append(np.asarray(dh_best[sel], dtype=np.float64))
    ids, cls, scr = np.concatenate(ids), np.concatenate(cls), np.concatenate(scr)
    sams, dhs = np.concatenate(sams), np.concatenate(dhs)
    if class_norm is not None:
        scr = scr.copy()
        for k in np.unique(cls):
            m = cls == k
            v = scr[m]
            if class_norm == 'median':
                scr[m] = v / max(np.median(v), 1e-12)
            elif class_norm == 'zscore':
                scr[m] = (v - v.mean()) / max(v.std(), 1e-12)
            elif class_norm == 'percentile':
                ranks = np.argsort(np.argsort(v, kind='stable'), kind='stable')
                scr[m] = (ranks + 1) / len(v)
            else:
                raise ValueError(class_norm)
    return ids, cls, scr, sams, dhs


def verify_against_cache(sc, pairs):
    folder = (ROOT / 'study_2027' / 'results' / 'selector_only' / sc['dataset']
              / f'split_{sc["split"]}' / 'rho_0.100')
    cache = np.load(folder / 'candidate_scores.npz')
    a = sorted(zip(cache['candidate_class_ids'].tolist(), cache['candidate_ids'].tolist(),
                   cache['reliability_scores'].tolist()))
    ids, cls, scr = pairs[:3]
    b = sorted(zip(cls.tolist(), ids.tolist(), scr.tolist()))
    if len(a) != len(b) or any(x[:2] != y[:2] for x, y in zip(a, b)):
        raise AssertionError(f'candidate set differs from cache: {sc["dataset"]} {sc["split"]}')
    maxdiff = max(abs(x[2] - y[2]) for x, y in zip(a, b))
    exact = all(x[2] == y[2] for x, y in zip(a, b))
    return {'n_pairs': len(a), 'max_abs_score_diff': maxdiff, 'bitwise_equal': exact}


# ----------------------------------------------------------------------------- selection
def quota(rho, size):
    return min(size, max(1, int(np.ceil(rho * size)))) if size else 0


def competitive(ids, cls, scr, sams, rho, classes, tie_rule='smaller_index', eps=0.0, rng=None):
    """Pre-admission competitive assignment with a pluggable rule for (near-)tied claimants."""
    order = np.lexsort((cls, scr, ids))  # group by id, then by score, then class
    ids_o, cls_o, scr_o, sam_o = ids[order], cls[order], scr[order], sams[order]
    starts = np.flatnonzero(np.r_[True, ids_o[1:] != ids_o[:-1]])
    ends = np.r_[starts[1:], len(ids_o)]
    owner_id, owner_cls, owner_scr = [], [], []
    n_tied = 0
    for s, e in zip(starts, ends):
        if e - s == 1:
            j = s
        else:
            best = scr_o[s]
            tied = np.arange(s, e)[scr_o[s:e] <= best + eps]
            if len(tied) > 1:
                n_tied += 1
                if tie_rule == 'smaller_index':
                    j = tied[np.argmin(cls_o[tied])]
                elif tie_rule == 'larger_index':
                    j = tied[np.argmax(cls_o[tied])]
                elif tie_rule == 'random':
                    j = tied[rng.integers(len(tied))]
                elif tie_rule == 'secondary_sam':
                    j = tied[np.lexsort((cls_o[tied], sam_o[tied]))[0]]
                elif tie_rule == 'abstain':
                    continue
                else:
                    raise ValueError(tie_rule)
            else:
                j = s
        owner_id.append(ids_o[j]); owner_cls.append(cls_o[j]); owner_scr.append(scr_o[j])
    owner_id, owner_cls, owner_scr = map(np.asarray, (owner_id, owner_cls, owner_scr))
    sel_ids, sel_lab = [], []
    for k in classes:
        m = np.flatnonzero(owner_cls == k)
        if len(m) == 0:
            continue
        o = m[np.lexsort((owner_id[m], owner_scr[m]))]
        o = o[:quota(rho, len(o))]
        sel_ids.append(owner_id[o]); sel_lab.append(owner_cls[o])
    sel_ids = np.concatenate(sel_ids) if sel_ids else np.array([], dtype=np.int64)
    sel_lab = np.concatenate(sel_lab) if sel_lab else np.array([], dtype=np.int64)
    o = np.argsort(sel_ids)
    return sel_ids[o], sel_lab[o], n_tied


def library_select(ids, cls, scr, rho, classes, name):
    out = select_pseudolabels(ids, cls, scr, np.ones(len(ids), bool),
                              {int(c): rho for c in classes}, name)
    return out['selected_ids'], out['selected_labels']


# ----------------------------------------------------------------------------- learner
_FEAT = {}


def features(dataset):
    if dataset not in _FEAT:
        with contextlib.redirect_stdout(io.StringIO()):
            hsi, lidar, *_ = load_data(dataset)
        if lidar.ndim == 2:
            lidar = lidar[..., None]
        cube = np.concatenate([np.asarray(hsi, np.float64), np.asarray(lidar, np.float64)], 2)
        flat = cube.reshape(-1, cube.shape[2])
        mean, sd = flat.mean(0), flat.std(0)
        sd[sd == 0] = 1.0
        z = (cube - mean) / sd
        win = uniform_filter(z, size=(5, 5, 1), mode='mirror')
        _FEAT[dataset] = np.concatenate([z, win], 2).reshape(-1, 2 * cube.shape[2]).astype(np.float32)
    return _FEAT[dataset]


def rf_eval(sc, train_ids, train_labels, seed):
    key = hashlib.sha256(json.dumps({
        'v': 'z_all_pixels+mean5x5_mirror_v1/RF500', 'dataset': sc['dataset'], 'split': sc['split'],
        'ids': hashlib.sha256(np.ascontiguousarray(train_ids, np.int64).tobytes()).hexdigest(),
        'lab': hashlib.sha256(np.ascontiguousarray(train_labels, np.int64).tobytes()).hexdigest(),
        'seed': seed}, sort_keys=True).encode()).hexdigest()[:32]
    path = FITS / f'{key}.json'
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    from sklearn.ensemble import RandomForestClassifier
    feat = features(sc['dataset'])
    model = RandomForestClassifier(n_estimators=500, max_features='sqrt', n_jobs=N_JOBS,
                                   random_state=seed)
    model.fit(feat[train_ids], train_labels)
    pred = model.predict(feat[sc['test_ids']])
    y = sc['test_labels']
    rec = {'OA': float(np.mean(pred == y)),
           'AA': float(np.mean([np.mean(pred[y == c] == c) for c in np.unique(y)]))}
    FITS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec), encoding='utf-8')
    return rec


def seed_arrays(sc):
    ids, labs = [], []
    for key, coords in sc['seeds'].items():
        for r, c in coords:
            ids.append(int(r) * sc['W'] + int(c)); labs.append(int(key.split('_')[1]))
    return np.array(ids, np.int64), np.array(labs, np.int64)


def pool_metrics(sc, sel_ids, sel_lab, classes, rf=True, rf_seeds=RF_SEEDS, ref=None):
    truth = sc['gt'].ravel()[sel_ids]
    counts = Counter(sel_lab.tolist())
    nz = [counts.get(k, 0) for k in classes]
    pos = [v for v in nz if v > 0]
    p = np.array(pos, float) / max(sum(pos), 1)
    rec = {'pool_size': int(len(sel_ids)),
           'purity': float(np.mean(truth == sel_lab)) if len(sel_ids) else float('nan'),
           'empty_classes': int(sum(v == 0 for v in nz)),
           'imbalance_max_min': float(max(pos) / min(pos)) if pos else float('nan'),
           'norm_entropy': float(-(p * np.log(p)).sum() / np.log(len(classes))) if len(pos) else 0.0,
           'class_counts': json.dumps({int(k): int(counts.get(k, 0)) for k in classes})}
    if ref is not None:
        a = set(zip(sel_ids.tolist(), sel_lab.tolist()))
        b = set(zip(ref[0].tolist(), ref[1].tolist()))
        rec['pairs_changed_vs_ref'] = len(a ^ b)
    if rf:
        s_ids, s_lab = seed_arrays(sc)
        train_ids = np.concatenate([s_ids, sel_ids]); train_lab = np.concatenate([s_lab, sel_lab])
        fits = [rf_eval(sc, train_ids, train_lab, s) for s in rf_seeds]
        rec['RF_OA'] = float(np.mean([f['OA'] for f in fits])) * 100
        rec['RF_AA'] = float(np.mean([f['AA'] for f in fits])) * 100
    return rec


# ----------------------------------------------------------------------------- analyses
def run_scene(dataset, split, writer_rows, class_rows, tie_rows, verify_rows, rf=True):
    t0 = time.perf_counter()
    sc = load_scene(dataset, split)
    classes = sorted(sc['per_class'])
    base = build_pairs(sc)
    v = verify_against_cache(sc, base)
    v.update(dataset=dataset, split=split)
    verify_rows.append(v)
    log(f'{dataset} split {split}: {v}')
    ids, cls, scr, sams, dhs = base

    # --- tie structure on default costs
    by_id = defaultdict(list)
    for i, k, s in zip(ids.tolist(), cls.tolist(), scr.tolist()):
        by_id[i].append((s, k))
    margins, exact_ties = [], 0
    for claims in by_id.values():
        if len(claims) > 1:
            claims.sort()
            margins.append(claims[1][0] - claims[0][0])
            exact_ties += claims[1][0] == claims[0][0]
    margins = np.array(margins)
    # joint vs independent nearest seed disagreement (R3.4)
    disagree, total = 0, 0
    for k, (sam, hres) in sc['per_class'].items():
        sam_best, dh_best = sam.min(1), hres.min(1)
        passed = sc['cand_local'] & (sam_best < sc['cfg']['T_sam']) & (dh_best < sc['cfg']['T_h'])
        disagree += int(np.sum(passed & (sam.argmin(1) != hres.argmin(1))))
        total += int(passed.sum())
    tie_rows.append({'dataset': dataset, 'split': split, 'eligible_pairs': len(ids),
                     'claimed_instances': len(by_id), 'contested_instances': len(margins),
                     'exact_ties': exact_ties,
                     'margin_q01': float(np.quantile(margins, 0.01)) if len(margins) else '',
                     'margin_q05': float(np.quantile(margins, 0.05)) if len(margins) else '',
                     'margin_q10': float(np.quantile(margins, 0.10)) if len(margins) else '',
                     'margin_q25': float(np.quantile(margins, 0.25)) if len(margins) else '',
                     'margin_median': float(np.median(margins)) if len(margins) else '',
                     'min_positive_margin': float(margins[margins > 0].min()) if np.any(margins > 0) else '',
                     'pairs_nearest_seed_differs': disagree, 'pairs_gate_passing': total})

    def add(analysis, variant, rho, rule, sel, ref=None, extra=None, seeds_=RF_SEEDS):
        rec = {'dataset': dataset, 'split': split, 'rho': rho, 'analysis': analysis,
               'variant': variant, 'rule': rule}
        rec.update(pool_metrics(sc, sel[0], sel[1], classes, rf=rf, rf_seeds=seeds_, ref=ref))
        if extra:
            rec.update(extra)
        writer_rows.append(rec)

    for rho in RHOS:
        # default pools; check own competitive implementation against the library
        comp_lib = library_select(ids, cls, scr, rho, classes, 'pre_admission_competitive')
        comp_own = competitive(ids, cls, scr, sams, rho, classes)
        assert np.array_equal(comp_lib[0], comp_own[0]) and np.array_equal(comp_lib[1], comp_own[1])
        indep = library_select(ids, cls, scr, rho, classes, 'independent')
        post = library_select(ids, cls, scr, rho, classes, 'post_admission_min_score')
        add('default', 'lambda=0.04', rho, 'independent', indep)
        add('default', 'lambda=0.04', rho, 'post_admission', post)
        add('default', 'lambda=0.04', rho, 'competitive', comp_lib[:2])

        # --- R1.2 class-wise contested distribution (rule independent of rho except admission)
        if rho == RHOS[0]:
            owner = {}
            for i, claims in by_id.items():
                owner[i] = min(claims)[1]
            for k in classes:
                mk = cls == k
                ck = ids[mk]
                contested = [i for i in ck.tolist() if len(by_id[i]) > 1]
                won = sum(owner[i] == k for i in contested)
                gt_k = sc['gt'].ravel()[ck]
                class_rows.append({
                    'dataset': dataset, 'split': split, 'class': k,
                    'candidates': int(len(ck)), 'contested': len(contested),
                    'contested_won': int(won), 'contested_lost': int(len(contested) - won),
                    'owned': int(sum(owner[i] == k for i in ck.tolist())),
                    'candidate_purity': float(np.mean(gt_k == k)) if len(ck) else '',
                    'contested_won_true': int(sum(owner[i] == k and sc['gt'].ravel()[i] == k for i in contested)),
                    'contested_lost_true': int(sum(owner[i] != k and sc['gt'].ravel()[i] == k for i in contested)),
                    'support_pixels_of_class': int(np.sum((sc['gt'] == k) & sc['support_mask'])),
                })
        for r, sel in (('independent', indep), ('competitive', comp_lib)):
            cc = Counter(sel[1].tolist())
            tr = sc['gt'].ravel()[sel[0]]
            for k in classes:
                m = sel[1] == k
                class_rows.append({'dataset': dataset, 'split': split, 'class': k,
                                   'rho': rho, 'rule': r, 'admitted': int(cc.get(k, 0)),
                                   'admitted_purity': float(np.mean(tr[m] == k)) if m.any() else ''})

        # --- R1.1 tie-breaking (exact and epsilon-near ties)
        for q in TIE_QUANTILES:
            eps = 0.0 if q == 0 else float(np.quantile(margins, q))
            for rule in TIE_RULES:
                reps = range(3) if rule == 'random' else range(1)
                for rep in reps:
                    rng = np.random.default_rng(1000 * split + rep)
                    s_ids, s_lab, n_tied = competitive(ids, cls, scr, sams, rho, classes,
                                                       tie_rule=rule, eps=eps, rng=rng)
                    add('tie_break', f'q={q}', rho, rule if rule != 'random' else f'random_{rep}',
                        (s_ids, s_lab), ref=comp_lib[:2],
                        extra={'eps': eps, 'n_tied_instances': n_tied},
                        seeds_=(rep,) if rule == 'random' else RF_SEEDS)

        # --- R1.3 lambda sensitivity
        for lam in LAMBDAS:
            p = build_pairs(sc, lam=lam)
            tag = 'inf' if math.isinf(lam) else f'{lam:g}'
            for r, name in (('independent', 'independent'), ('post_admission', 'post_admission_min_score'),
                            ('competitive', 'pre_admission_competitive')):
                sel = library_select(*p[:3], rho, classes, name)
                ref = indep if r == 'independent' else (post if r == 'post_admission' else comp_lib)
                add('lambda', f'lambda={tag}', rho, r, sel, ref=ref[:2])

        # --- R3.4 joint multimodal reference
        for gate, cost in (('independent', 'joint'), ('joint', 'joint')):
            p = build_pairs(sc, gate=gate, cost=cost)
            for r, name in (('independent', 'independent'), ('competitive', 'pre_admission_competitive')):
                sel = library_select(*p[:3], rho, classes, name)
                add('joint_reference', f'gate={gate},cost={cost}', rho, r, sel,
                    ref=(indep if r == 'independent' else comp_lib)[:2],
                    extra={'eligible_pairs': len(p[0])})

        # --- R3.5 class-dependent normalisation (independent pool unchanged by construction)
        for norm in ('median', 'zscore', 'percentile'):
            p = build_pairs(sc, class_norm=norm)
            sel = library_select(*p[:3], rho, classes, 'pre_admission_competitive')
            add('class_norm', f'norm={norm}', rho, 'competitive', sel, ref=comp_lib[:2])
            sel_i = library_select(*p[:3], rho, classes, 'independent')
            assert set(zip(sel_i[0].tolist(), sel_i[1].tolist())) == set(zip(indep[0].tolist(), indep[1].tolist()))
    log(f'{dataset} split {split} done in {time.perf_counter() - t0:.0f}s')


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, 'w', newline='', encoding='utf-8') as h:
        w = csv.DictWriter(h, fieldnames=keys)
        w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default='MUUFL,Trento')
    ap.add_argument('--splits', default=','.join(map(str, SPLITS)))
    ap.add_argument('--no-rf', action='store_true')
    a = ap.parse_args()
    rows, class_rows, tie_rows, verify_rows = [], [], [], []
    tag = '' if not a.no_rf else '_norf'
    for ds in a.datasets.split(','):
        for sp in map(int, a.splits.split(',')):
            run_scene(ds, sp, rows, class_rows, tie_rows, verify_rows, rf=not a.no_rf)
            write_csv(OUT / f'pools{tag}.csv', rows)
            write_csv(OUT / f'classwise{tag}.csv', class_rows)
            write_csv(OUT / f'ties{tag}.csv', tie_rows)
            write_csv(OUT / f'verify{tag}.csv', verify_rows)
    log('all done')


if __name__ == '__main__':
    main()
