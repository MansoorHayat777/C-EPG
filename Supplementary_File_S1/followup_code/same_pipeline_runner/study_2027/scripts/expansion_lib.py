"""Shared reuse layer for the Augsburg dataset expansion (two protocols).

Frozen code is reused only by importing functions read-only or by running
main_epg.py as a subprocess with its existing CLI options; no frozen file is
modified. What is reused, and from where:
  dataset_epg.load_data, epg_module.{compute_normalization_stats,
  normalize_with_stats, epg_sample_selection}, generate_seeds.load_seeds_from_json,
  study_2027.selectors.select_pseudolabels      (selection, as in the paper runs)
  run_selector_analysis.{METHODS, sha256}          (selector-only analysis)
  build_budget_controls.{build, cache_dir}         (label-blind budget controls)
  run_critical_experiments.{validate, digest, git_head, now, BUDGET_CONTROLS,
  DEFAULT_MODEL_SEED}                              (manifest / validation scheme)
  run_class_budget_priority_queue.active_jobs              (RUNNING-manifest activity check)

Why `extract` / `evaluate` are re-stated here rather than imported:
run_selector_analysis hard-codes the protocol name `<DS>-Inductive-v1` and the
cache folders of the submitted suites, so it cannot address
`Augsburg-Released-v1` or Augsburg-only folders. The two functions below follow
it line by line; the only differences are (i) the protocol directory and cache
folder, (ii) the cache input record also stores the protocol name and the
thresholds, and (iii) for the released protocol pool purity is left empty
(candidates are mostly unlabelled pixels) and a purity on the labelled part is
reported in separate columns.

Protocols
  pixel    : protocols/Augsburg-Inductive-v1  (80/20 pixel-stratified, K = 5),
             submitted GT-occupied candidate domain        tag suffix ''
  released : protocols/Augsburg-Released-v1   (released train/test maps, K = 5
             seeds from the released training map), label-blind raw-data
             candidate domain (--candidate-mask raw_data)  tag suffix '_rel'
EPG thresholds: pixel uses config_epg.py (T_sam 0.3057, T_h 0.4603); released uses its own
pair from augsburg_released_threshold_calibration.json (calibrated without any released
test pixel), passed to main_epg.py with --epg-t-sam / --epg-t-h (thresholds()).
Caches: study_2027/results/extensions/augsburg_{pixel,released}/selector_only/
        Augsburg/split_<s>/rho_<rho>/   (new, Augsburg-only folders)
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
for _p in (str(ROOT), str(SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from config_epg import get_epg_config, get_training_config  # noqa: E402
from dataset_epg import load_data  # noqa: E402
from epg_module import (compute_normalization_stats, normalize_with_stats,  # noqa: E402
                        epg_sample_selection)
from generate_seeds import load_seeds_from_json  # noqa: E402
from study_2027.selectors import select_pseudolabels  # noqa: E402
import build_budget_controls as bbc  # noqa: E402
import run_selector_analysis as rsa  # noqa: E402

OUT = ROOT / 'study_2027'
DATASET = 'Augsburg'
SPLITS = (42, 123, 2021, 3407, 9999)
SELECTOR_RHOS = (0.05, 0.10)
DOWNSTREAM_RHOS = (0.10, 0.05)          # main cell first
PATCH = 9                               # PGPL base default (BASE_TRAINING_CONFIG['patch_size'])
MODEL_SEED = 2026                       # run_critical_experiments.DEFAULT_MODEL_SEED
PROPOSED = 'pre_admission_competitive'
BUDGETS = ('budget_proportional_independent', 'budget_uniform_independent',
           'budget_uncontested_independent')
DOWNSTREAM_METHODS = (PROPOSED, 'independent', 'post_admission_min_score',
                      'class_count_matched_independent') + BUDGETS
# Analysis-plan amendment (2026-11-08, before any Augsburg training run): training is not bit-wise
# deterministic (AUDIT_LOG.md: byte-identical pools and seed differed by up to 8.28 pp OA). The full
# grid runs with model seed 2026; a separate, final 'seeds' stage replicates these four methods at
# rho 0.10 in both protocols with model seeds 1337 and 3407 (tags with the _m<seed> suffix, as in
# run_critical_experiments.py). analyze_dataset_expansion.py averages OA over model seeds within a
# split before pairing (seed-averaged section).
SEED_STAGE_METHODS = (PROPOSED, 'post_admission_min_score', 'class_count_matched_independent',
                      'budget_uncontested_independent',
                      # 2026-11-08, user decision before any Augsburg run: all three label-blind budget
                      # controls get 3 seeds so the reading rule compares 3-seed means throughout.
                      'budget_proportional_independent', 'budget_uniform_independent')
SEED_STAGE_SEEDS = (1337, 3407)
SEED_STAGE_RHOS = (0.10,)
# EPG thresholds per protocol. Pixel-stratified: config_epg.py (= augsburg_threshold_calibration.json).
# Released maps: a separate label-free calibration that uses no released test pixel
# (augsburg_released_threshold_calibration.json, THRESHOLD_CALIBRATION.md, last section), passed to
# main_epg.py with --epg-t-sam / --epg-t-h; config_epg.py is not changed for it.
PIXEL_CALIBRATION = OUT / 'tables' / 'extensions' / 'augsburg_threshold_calibration.json'
RELEASED_CALIBRATION = OUT / 'tables' / 'extensions' / 'augsburg_released_threshold_calibration.json'
PROTOCOLS = {
    'pixel': {
        'protocol': 'Augsburg-Inductive-v1', 'candidate_mask': 'submitted_gt',
        'suite': 'augsburg_pixel', 'suffix': '',
        'title': 'Protocol A: pixel-stratified splits (Augsburg-Inductive-v1)',
        'note': ('80/20 stratified per class from the union of the released maps, K = 5 seeds per class '
                 'from the support part, same rule and split seeds as MUUFL/Trento/Houston '
                 '(create_inductive_protocol.py). Candidates: the submitted GT-occupied domain minus test '
                 'pixels and seeds (occupancy only; labels unread). Test pixels are interleaved with support '
                 'pixels, so this protocol is not geographically separated.')},
    'released': {
        'protocol': 'Augsburg-Released-v1', 'candidate_mask': 'raw_data',
        'suite': 'augsburg_released', 'suffix': '_rel',
        'title': 'Protocol B: released, geographically separated maps (Augsburg-Released-v1)',
        'note': ('support = released training map (761 px), test = released testing map (77,533 px), fixed '
                 'for every split seed; K = 5 seeds per class drawn only from the released training map with '
                 'numpy.random.default_rng(split seed), so the five "splits" differ only in their seeds and '
                 'share one test set (class 6 has 7 training pixels, so its seed sets overlap heavily). '
                 'The five per-split differences are therefore not independent replicates: for this protocol '
                 'the t-intervals and Wilcoxon p-values are descriptive summaries, not inference. '
                 'Candidates: the label-blind raw-data mask (every valid pixel that is neither a released test '
                 'pixel nor a seed; --candidate-mask raw_data); test pixels are never candidates. '
                 'EPG thresholds: this protocol has its own pair (THRESHOLD_CALIBRATION.md, released-protocol '
                 'section), calibrated by the same label-free quantile transfer on its own candidate domain '
                 '(raw-data, non-test, non-seed pixels of split 42) against the raw-data domains of the '
                 'references, so no released test pixel (label, spectrum, elevation or occupancy) was used to '
                 'choose them. They are passed with --epg-t-sam / --epg-t-h and recorded in every manifest. '
                 '(The Protocol A values were calibrated on a domain that is 99.0% released test pixels and are '
                 'therefore not used here.)')},
}


def thresholds(pkey):
    """EPG (T_sam, T_h) for a protocol, with their source; see PIXEL_CALIBRATION / RELEASED_CALIBRATION."""
    if pkey == 'released':
        rec = json.loads(RELEASED_CALIBRATION.read_text(encoding='utf-8'))['released']
        return {'T_sam': float(rec['tau_sam']), 'T_h': float(rec['tau_h']),
                'source': RELEASED_CALIBRATION.relative_to(ROOT).as_posix(),
                'via': 'command line (--epg-t-sam / --epg-t-h)'}
    cfg = get_epg_config(DATASET)
    return {'T_sam': float(cfg['T_sam']), 'T_h': float(cfg['T_h']),
            'source': "config_epg.py EPG_CONFIG_OVERRIDES['Augsburg'] (= "
                      + PIXEL_CALIBRATION.relative_to(ROOT).as_posix() + ')',
            'via': 'config_epg.py'}


# ----------------------------------------------------------------------------- paths

def split_dir(pkey, split):
    return ROOT / 'protocols' / PROTOCOLS[pkey]['protocol'] / f'split_{split}'


def cache_dir(pkey, split, rho):
    # Same layout as build_budget_controls.cache_dir for a non-original suite, so
    # bbc.build() can be called unchanged on these folders.
    return bbc.cache_dir(DATASET, split, rho, PROTOCOLS[pkey]['suite'])


def tag(pkey, split, rho, method, model_seed=MODEL_SEED):
    seed_tag = '' if model_seed == MODEL_SEED else f'_m{model_seed}'
    return (f'{DATASET.lower()}_s{split}_r{int(round(rho * 1000)):03d}_{method}'
            f'{PROTOCOLS[pkey]["suffix"]}{seed_tag}')


def selector_table(pkey):
    return OUT / 'tables' / 'extensions' / f'augsburg_{pkey}_SELECTOR_ONLY.csv'


def budget_table(pkey):
    return OUT / 'tables' / 'extensions' / f'augsburg_{pkey}_BUDGET_CONTROLS_SELECTOR_ONLY.csv'


# ----------------------------------------------------------------------------- data

def _load(pkey, split):
    sdir = split_dir(pkey, split)
    if not sdir.exists():
        raise FileNotFoundError(sdir)
    key = f'PGPL_{DATASET.upper()}_SPLIT_DIR'
    previous = os.environ.get(key)
    os.environ[key] = str(sdir)
    try:
        return sdir, load_data(DATASET)
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


def candidate_valid_mask(pkey, hsi, lidar, gt):
    if PROTOCOLS[pkey]['candidate_mask'] == 'raw_data':
        # main_epg.py / run_selector_analysis.py raw-data mask (label-blind).
        return (np.all(np.isfinite(hsi), axis=2) & np.all(np.isfinite(lidar), axis=2)
                & (np.linalg.norm(hsi, axis=2) > 0))
    return gt != 0


def extract(pkey, split, rho):
    """run_selector_analysis.extract for an Augsburg protocol (see module docstring)."""
    spec = PROTOCOLS[pkey]
    raw = spec['candidate_mask'] == 'raw_data'
    sdir, (hsi, lidar, support, test, gt) = _load(pkey, split)
    valid = candidate_valid_mask(pkey, hsi, lidar, gt)
    support_mask, test_mask = support != 0, test != 0
    if np.any(support_mask & test_mask):
        raise AssertionError('Support/test masks overlap')
    seed_path = sdir / f'seeds_{DATASET.lower()}.json'
    seeds = load_seeds_from_json(str(seed_path))
    gold = np.zeros_like(valid)
    for coords in seeds.values():
        for row, col in coords:
            if not support_mask[row, col]:
                raise AssertionError('Seed outside support mask')
            gold[row, col] = True
    cfg = get_epg_config(DATASET)
    thr = thresholds(pkey)
    folder = cache_dir(pkey, split, rho)
    folder.mkdir(parents=True, exist_ok=True)
    stats_path = folder / 'normalization_stats.json'
    cache_path = folder / 'candidate_scores.npz'
    inputs = {
        'support_mask': rsa.sha256(sdir / 'support_mask.mat'),
        'test_mask': rsa.sha256(sdir / 'test_mask.mat'),
        'seeds': rsa.sha256(seed_path),
        'candidate_mask': spec['candidate_mask'],
        'protocol_family': pkey,
        'protocol': spec['protocol'],
        'T_sam': thr['T_sam'], 'T_h': thr['T_h'], 'lambda_epg': cfg['lambda_epg'],
    }
    if cache_path.exists():
        metadata_path = folder / 'input_hashes.json'
        if not metadata_path.exists():
            raise RuntimeError(f'Augsburg cache lacks input metadata: {cache_path}')
        prior = json.loads(metadata_path.read_text(encoding='utf-8'))
        if any(prior.get(key) != value for key, value in inputs.items()):
            raise RuntimeError(f'Augsburg cache input changed: {cache_path}')
        if prior.get('candidate_scores') != rsa.sha256(cache_path):
            raise RuntimeError(f'Augsburg cache hash changed: {cache_path}')
    else:
        compute_normalization_stats(hsi, lidar, valid & ~test_mask, str(stats_path))
        hsi_norm, lidar_norm = normalize_with_stats(hsi, lidar, str(stats_path))
        epg_sample_selection(
            hsi_norm, lidar_norm, gt, seeds, gold, test_mask,
            T_sam=thr['T_sam'], T_h=thr['T_h'], topk_per_class=rho,
            lambda_epg=cfg['lambda_epg'], exclude_test_from_candidates=True,
            candidate_cache_path=str(cache_path),
            selection_mask_path=str(folder / 'legacy_mask.npy'),
            selection_labels_path=str(folder / 'legacy_labels.npy'),
            valid_mask_override=valid if raw else None)
        (folder / 'input_hashes.json').write_text(json.dumps({**inputs,
            'candidate_scores': rsa.sha256(cache_path),
            'normalization_stats': rsa.sha256(stats_path),
            'gt_occupancy_derived': not raw,
            'thresholds_source': thr['source'],
        }, indent=2), encoding='utf-8')
    cache = np.load(cache_path)
    ids = cache['candidate_ids']
    classes = cache['candidate_class_ids']
    scores = cache['reliability_scores']
    budgets = {int(c): rho for c in cache['class_ids']}
    domain = valid & ~gold & ~test_mask
    info = {'valid_pixels': int(valid.sum()), 'test_pixels': int(test_mask.sum()),
            'seeds': int(gold.sum()), 'candidate_domain_pixels': int(domain.sum()),
            'domain_ids': np.flatnonzero(domain.ravel()), 'gold_ids': np.flatnonzero(gold.ravel())}
    return folder, gt, test_mask, ids, classes, scores, budgets, info


def evaluate(pkey, split, rho):
    """run_selector_analysis.evaluate for an Augsburg protocol; returns (rows, cell summary)."""
    label_blind = PROTOCOLS[pkey]['candidate_mask'] == 'raw_data'
    folder, gt, test_mask, ids, classes, scores, budgets, info = extract(pkey, split, rho)
    if np.any(test_mask.ravel()[ids]):
        raise AssertionError('Test coordinate admitted to candidate cache')
    if np.any(np.isin(ids, info['gold_ids'])) or not np.all(np.isin(ids, info['domain_ids'])):
        raise AssertionError('Candidate outside the candidate domain (seed, test or invalid pixel)')
    selected = {}
    base_kwargs = (ids, classes, scores, np.ones(len(ids), dtype=bool), budgets)
    competitive = select_pseudolabels(*base_kwargs, PROPOSED)
    target = len(competitive['selected_ids'])
    rows = []
    gt_flat = gt.ravel()
    for method in rsa.METHODS:
        for replicate in (range(5) if method == 'random_removal' else range(1)):
            config = {'target_count': target} if method in ('count_matched_score', 'random_removal') else {}
            if method == 'fixed_ids_independent_labels':
                config['target_ids'] = competitive['selected_ids']
            if method == 'class_count_matched_independent':
                config['target_class_counts'] = competitive['class_counts']
            try:
                out = select_pseudolabels(*base_kwargs, method, seed=replicate, config=config)
            except ValueError as e:
                if ('Fixed IDs must be unique' in str(e) or
                        'Target per-class count is infeasible' in str(e)):
                    print(f'SKIP control {method} on {DATASET} {pkey} split {split} rho {rho}: {e}', flush=True)
                    continue
                raise
            name = f'{method}_seed{replicate}' if method == 'random_removal' else method
            selected[name] = out
            picked_ids, picked_labels = out['selected_ids'], out['selected_labels']
            truth = gt_flat[picked_ids]
            correct = truth == picked_labels
            labelled = truth > 0
            selection_path = folder / f'{name}_selection.npz'
            if selection_path.exists():
                prior = np.load(selection_path)
                if not (np.array_equal(prior['selected_ids'], picked_ids) and
                        np.array_equal(prior['selected_labels'], picked_labels) and
                        np.array_equal(prior['selected_scores'], out['selected_scores'])):
                    raise AssertionError(f'Existing selection changed: {selection_path}')
            else:
                np.savez_compressed(selection_path, selected_ids=picked_ids,
                                    selected_labels=picked_labels,
                                    selected_scores=out['selected_scores'])
            rows.append({
                'dataset': DATASET, 'split_seed': split, 'rho': rho,
                'method': method, 'replicate_seed': replicate if method == 'random_removal' else '',
                'unique_selected': len(picked_ids),
                'admitted_pairs_before_dedup': out['conflict_counts']['admitted_pairs'],
                'multi_claimed_eligible': out['conflict_counts']['eligible_multi_claimed_samples'],
                'multi_admitted_before_dedup': out['conflict_counts']['admitted_multi_claimed_samples'],
                'pool_purity': '' if label_blind else (float(np.mean(correct)) if len(correct) else ''),
                'correct_pseudo_labels': '' if label_blind else int(np.sum(correct)),
                'mean_cost': float(np.mean(out['selected_scores'])) if len(picked_ids) else '',
                'class_counts_json': json.dumps(out['class_counts'], sort_keys=True),
                'runtime_ms': out['runtime_ms'], 'OA': '', 'AA': '',
                'macro_F1': '', 'kappa': '', 'result_level': 'selector_only',
                'protocol': PROTOCOLS[pkey]['protocol'],
                'labelled_in_pool': int(labelled.sum()),
                'purity_on_labelled': float(np.mean(correct[labelled])) if labelled.any() else '',
            })
    legacy_mask = np.load(folder / 'legacy_mask.npy').ravel()
    legacy_labels = np.load(folder / 'legacy_labels.npy').ravel()
    base = selected['independent']
    if not np.array_equal(np.flatnonzero(legacy_mask), base['selected_ids']):
        raise AssertionError(f'Independent IDs differ from legacy on {DATASET} {pkey} split {split}')
    if not np.array_equal(legacy_labels[base['selected_ids']], base['selected_labels']):
        raise AssertionError(f'Independent labels differ from legacy on {DATASET} {pkey} split {split}')
    claims = {}
    for sample, label in zip(ids.tolist(), classes.tolist()):
        claims.setdefault(sample, set()).add(int(label))
    cell = {'protocol': pkey, 'split': split, 'rho': rho,
            'candidate_domain_pixels': info['candidate_domain_pixels'], 'valid_pixels': info['valid_pixels'],
            'test_pixels': info['test_pixels'], 'seeds': info['seeds'],
            'candidate_pairs': int(len(ids)), 'unique_candidates': len(claims),
            'contested_candidates': sum(len(v) > 1 for v in claims.values()),
            'candidates_per_class': {int(c): int(np.sum(classes == c)) for c in sorted(budgets)},
            'test_candidates': int(np.sum(test_mask.ravel()[ids])),
            'pools': {name: {'size': int(len(out['selected_ids'])),
                             'contested_among_admitted': int(out['conflict_counts']['admitted_multi_claimed_samples'])}
                      for name, out in selected.items() if not name.startswith('random_removal')}}
    return rows, cell, gt


def build_budgets(pkey, split, rho, gt):
    """build_budget_controls.build on the Augsburg cache folder (unchanged function)."""
    gt_for_purity = None
    if PROTOCOLS[pkey]['candidate_mask'] != 'raw_data':
        gt_for_purity = np.asarray(gt, dtype=np.int64)
        gt_for_purity[gt_for_purity < 0] = 0
    return bbc.build(DATASET, split, rho, PROTOCOLS[pkey]['suite'], gt_for_purity)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# ----------------------------------------------------------------------------- downstream jobs

def job_spec(pkey, split, rho, method, model_seed=MODEL_SEED):
    """Command and paths for one downstream job, as run_critical_experiments.run builds them."""
    import run_critical_experiments as rce
    spec = PROTOCOLS[pkey]
    sdir = split_dir(pkey, split)
    cdir = cache_dir(pkey, split, rho)
    cache = cdir / 'candidate_scores.npz'
    expected = cdir / f'{method}_selection.npz'
    command = [sys.executable, '-u', 'main_epg.py', '--dataset', DATASET,
               '--patch-size', str(PATCH), '--strict-inductive',
               '--seeds-path', str(sdir / f'seeds_{DATASET.lower()}.json'),
               '--random-seed', str(model_seed), '--experiment', tag(pkey, split, rho, method, model_seed),
               '--study-run',
               '--epg-selector', ('class_count_matched_independent' if method in rce.BUDGET_CONTROLS else method),
               '--epg-topk', str(rho),
               '--epg-candidate-cache-in', str(cache), '--skip-visualization']
    if spec['candidate_mask'] == 'raw_data':
        command.extend(['--candidate-mask', 'raw_data'])
    thr = thresholds(pkey)
    if pkey == 'released':
        # Separate released-protocol thresholds (config_epg.py holds the pixel-protocol values).
        command.extend(['--epg-t-sam', repr(thr['T_sam']), '--epg-t-h', repr(thr['T_h'])])
    counts_file = None
    if method == 'class_count_matched_independent':
        counts_file = cdir / f'{PROPOSED}_selection.npz'
    if method in rce.BUDGET_CONTROLS:
        counts_file = cdir / rce.BUDGET_CONTROLS[method]
    if counts_file is not None:
        command.extend(['--epg-class-counts-path', str(counts_file)])
    return {'tag': tag(pkey, split, rho, method, model_seed), 'command': command, 'split_dir': sdir,
            'cache': cache, 'expected': expected, 'counts_file': counts_file, 'thresholds': thr}


NOT_CONSTRUCTIBLE = 'not constructible'


def selection_state(js):
    """'ready'; NOT_CONSTRUCTIBLE when the selector stage ran but could not build this control on the
    split (cache present, selection file absent; run_job skips it); else 'selector stage missing'."""
    if js['cache'].exists() and not js['expected'].exists():
        return NOT_CONSTRUCTIBLE
    if js['cache'].exists() and (js['counts_file'] is None or js['counts_file'].exists()):
        return 'ready'
    return 'selector stage missing'


def run_job(pkey, split, rho, method, model_seed=MODEL_SEED):
    """run_critical_experiments.run for an Augsburg job (same manifest / validation scheme)."""
    import torch
    import run_critical_experiments as rce
    js = job_spec(pkey, split, rho, method, model_seed)
    t, command, sdir, cache, expected = js['tag'], js['command'], js['split_dir'], js['cache'], js['expected']
    if cache.exists() and not expected.exists():
        print(f'SKIP {t}: selector analysis did not produce this control', flush=True)
        return 'skipped'
    if not (cache.exists() and expected.exists()):
        raise FileNotFoundError(f'Run the selector stage first: {cache.parent}')
    if js['counts_file'] is not None and not js['counts_file'].exists():
        raise FileNotFoundError(f'Run the selector stage first (budget/class counts): {js["counts_file"]}')
    output_dir = OUT / 'results' / 'experiments' / t / DATASET
    manifest_dir, logs_dir = OUT / 'manifests', OUT / 'logs'
    manifest_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / f'{t}.json'
    config = {'command': command, 'source_commit': rce.git_head(),
              'source_hashes': {name: rce.digest(ROOT / name) for name in (
                  'main_epg.py', 'epg_module.py', 'dataset_epg.py', 'train_epg.py',
                  'S2Enet.py', 'config_epg.py', 'study_2027/selectors/common.py', 'test.py')},
              'protocol_hashes': {p.name: rce.digest(p) for p in (
                  sdir / 'support_mask.mat', sdir / 'test_mask.mat',
                  sdir / f'seeds_{DATASET.lower()}.json')},
              'candidate_cache_sha256': rce.digest(cache),
              'epg_thresholds': js['thresholds']}
    if js['counts_file'] is not None:
        config['class_counts_file_sha256'] = rce.digest(js['counts_file'])
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding='utf-8'))
        if old['config_hash'] != config_hash:
            same_run = all(old.get(k) == config.get(k) for k in
                           ('command', 'protocol_hashes', 'candidate_cache_sha256', 'class_counts_file_sha256',
                            'epg_thresholds'))
            if old['status'] == 'VALIDATED' and same_run:
                okay, reason = rce.validate(output_dir, expected)
                if okay:
                    print(f'SKIP {t}: {reason} (validated under an earlier source revision; '
                          'see manifest source_hashes)', flush=True)
                    return 'validated'
            raise RuntimeError(f'Existing manifest has a different configuration: {manifest_path}')
        if old['status'] == 'VALIDATED':
            okay, reason = rce.validate(output_dir, expected)
            if okay:
                print(f'SKIP {t}: {reason}', flush=True)
                return 'validated'
            raise RuntimeError(f'Previously validated job failed revalidation: {reason}')
        if output_dir.exists() and any(output_dir.iterdir()):
            raise RuntimeError(f'Incomplete job has outputs; inspect before safe restart: {output_dir}')
    elif output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(f'Output exists without manifest: {output_dir}')
    env = os.environ.copy()
    env[f'PGPL_{DATASET.upper()}_SPLIT_DIR'] = str(sdir)
    manifest = {**config, 'config_hash': config_hash, 'status': 'RUNNING',
                'started_utc': rce.now(), 'finished_utc': None, 'exit_code': None,
                'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',
                'environment': {'python': sys.version, 'torch': torch.__version__,
                                'numpy': np.__version__, 'cuda': torch.version.cuda},
                'stdout_log': str((logs_dir / f'{t}.stdout.log').relative_to(ROOT)),
                'stderr_log': str((logs_dir / f'{t}.stderr.log').relative_to(ROOT)),
                'output_dir': str(output_dir.relative_to(ROOT)),
                'protocol': PROTOCOLS[pkey]['protocol']}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'RUN {t}', flush=True)
    with open(logs_dir / f'{t}.stdout.log', 'w', encoding='utf-8') as stdout, open(
            logs_dir / f'{t}.stderr.log', 'w', encoding='utf-8') as stderr:
        process = subprocess.run(command, cwd=ROOT, env=env, stdout=stdout, stderr=stderr)
    manifest['exit_code'] = process.returncode
    manifest['finished_utc'] = rce.now()
    okay, reason = rce.validate(output_dir, expected) if process.returncode == 0 else (False, 'nonzero exit')
    manifest['status'] = 'VALIDATED' if okay else 'FAILED'
    manifest['validation'] = reason
    manifest['checkpoints'] = [str(p.relative_to(ROOT)) for p in
                               (OUT / 'models' / 'experiments' / t / DATASET).glob('*.pt')]
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    if not okay:
        raise RuntimeError(f'{t}: {reason}; see {manifest_path}')
    print(f'VALIDATED {t}', flush=True)
    return 'ran'


def manifest_status(t):
    path = OUT / 'manifests' / f'{t}.json'
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding='utf-8')).get('status')
    except (OSError, ValueError):
        return 'UNREADABLE'


_PS_BARE = re.compile(r'[A-Za-z0-9_\-.:\\/+=]+')


def _ps_quote(arg):
    arg = str(arg)
    return arg if _PS_BARE.fullmatch(arg) else "'" + arg.replace("'", "''") + "'"


def format_command(command):
    """A pasteable command line: PowerShell on Windows (call operator, single-quoted where needed),
    POSIX shell elsewhere."""
    if os.name == 'nt':
        return '& ' + ' '.join(_ps_quote(c) for c in command)
    return ' '.join(shlex.quote(str(c)) for c in command)


def format_env(name, value):
    """Environment assignment in the same shell syntax as format_command."""
    if os.name == 'nt':
        return f"$env:{name} = '" + str(value).replace("'", "''") + "'"
    return f'export {name}={shlex.quote(str(value))}'


# ----------------------------------------------------------------------------- queue guard

QUEUE_SCRIPTS = ('run_class_budget_priority_queue.py', 'run_round3_experiments.py', 'run_critical_experiments.py',
                 'main_epg.py')


def _command_lines():
    """Command lines of running processes: psutil if importable, else PowerShell CIM."""
    try:
        import psutil
        lines = []
        for proc in psutil.process_iter(['pid', 'cmdline']):
            try:
                if proc.info['pid'] != os.getpid() and proc.info['cmdline']:
                    lines.append(' '.join(proc.info['cmdline']))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return lines, 'psutil'
    except ImportError:
        pass
    ps = ('Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -and $_.ProcessId -ne %d } '
          '| ForEach-Object { $_.CommandLine }' % os.getpid())
    out = subprocess.run(['powershell', '-NoProfile', '-NonInteractive', '-Command', ps],
                         capture_output=True, text=True, timeout=120)
    if out.returncode != 0:
        raise RuntimeError(f'process listing failed: {out.stderr.strip()[:300]}')
    return [line for line in out.stdout.splitlines() if line.strip()], 'powershell'


def busy_processes():
    lines, how = _command_lines()
    hits = [line for line in lines
            if 'python' in line.lower() and any(name in line for name in QUEUE_SCRIPTS)]
    return hits, how


def active_manifests():
    from run_class_budget_priority_queue import active_jobs  # RUNNING manifest with stdout log < 10 min old
    return active_jobs()


def queue_state():
    procs, how = busy_processes()
    return {'processes': procs, 'manifests': active_manifests(), 'method': how}


def wait_for_queue(checks=4, interval=30, busy_sleep=60, max_detection_errors=10):
    """Return once 4 consecutive checks, 30 s apart, see no queue process and no active manifest."""
    idle, errors = 0, 0
    while idle < checks:
        try:
            state = queue_state()
            errors = 0
        except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
            errors += 1
            print(f'[{datetime.now():%H:%M:%S}] queue check failed ({exc}); treating as busy', flush=True)
            if errors >= max_detection_errors:
                raise RuntimeError('Cannot list processes; refusing to start GPU jobs blind') from exc
            idle = 0
            time.sleep(busy_sleep)
            continue
        if state['processes'] or state['manifests']:
            idle = 0
            what = state['manifests'][:1] or [p[:120] for p in state['processes'][:1]]
            print(f'[{datetime.now():%H:%M:%S}] waiting: queue active ({what[0]})', flush=True)
            time.sleep(busy_sleep)
        else:
            idle += 1
            print(f'[{datetime.now():%H:%M:%S}] idle check {idle}/{checks} ({state["method"]})', flush=True)
            if idle < checks:
                time.sleep(interval)


# ----------------------------------------------------------------------------- preflight

PATCH_FILE = OUT / 'pending_patches' / 'test.py.patch'
PATCH_FIRST = 'apply study_2027/pending_patches/test.py.patch first'


def patch_applies_cleanly():
    """(ok, detail) of `git apply --check` for the pending test.py patch (read-only)."""
    try:
        out = subprocess.run(['git', 'apply', '--check', str(PATCH_FILE.relative_to(ROOT))], cwd=ROOT,
                             capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f'git apply --check could not run ({exc})'
    return out.returncode == 0, (out.stderr.strip() or out.stdout.strip())[:300]


def preflight(require_cuda=True, require_patch=True):
    """Problems that would make every Augsburg GPU job fail or be mis-specified.

    require_patch=False (used only by --wait-only, while the queue still runs and test.py must not be
    touched) accepts an unpatched test.py provided the pending patch applies cleanly."""
    problems = []
    probe = ("import sys\n"
             "try:\n    import test, config_epg\n"
             "except ImportError as e:\n    print(e); sys.exit(3)\n"
             "try:\n    n = test._get_target_names('Augsburg')\n"
             "except ValueError as e:\n    print(e); sys.exit(4)\n"
             "sys.exit(0 if list(n) == config_epg.DATASET_CONFIG['Augsburg']['class_names'] else 5)\n")
    check = subprocess.run([sys.executable, '-c', probe], cwd=ROOT, capture_output=True, text=True)
    detail = (check.stdout.strip() or check.stderr.strip()).splitlines()[-1:] or ['']
    if check.returncode == 3:
        problems.append(f'cannot import test.py in this Python ({detail[0]}); run from the base conda environment')
    elif check.returncode == 4:
        if require_patch:
            problems.append(f'{PATCH_FIRST}: test.py has no Augsburg class names, so every Augsburg run would '
                            'crash at its first evaluation. After the GPU queue has finished: git apply --check '
                            'study_2027/pending_patches/test.py.patch; git apply '
                            'study_2027/pending_patches/test.py.patch')
        else:
            okay, why = patch_applies_cleanly()
            if not okay:
                problems.append(f'test.py is unpatched and the pending patch does NOT apply cleanly ({why})')
    elif check.returncode != 0:
        problems.append(f'test.py Augsburg class names differ from config_epg or the probe failed ({detail[0]})')
    cfg = get_epg_config(DATASET)
    if PIXEL_CALIBRATION.exists():
        calib = json.loads(PIXEL_CALIBRATION.read_text(encoding='utf-8'))['augsburg']
        if (cfg['T_sam'], cfg['T_h']) != (calib['tau_sam'], calib['tau_h']):
            problems.append(f'config_epg Augsburg thresholds {cfg["T_sam"], cfg["T_h"]} differ from the pixel-protocol '
                            f'calibration {calib["tau_sam"], calib["tau_h"]}')
    else:
        problems.append(f'missing {PIXEL_CALIBRATION.relative_to(ROOT)}')
    if not RELEASED_CALIBRATION.exists():
        problems.append(f'missing {RELEASED_CALIBRATION.relative_to(ROOT)} (run calibrate_thresholds.py)')
    for pkey in PROTOCOLS:
        try:
            thr = thresholds(pkey)
        except (OSError, KeyError, ValueError) as exc:
            problems.append(f'{pkey}: cannot read thresholds ({exc})')
            continue
        stale = []
        for split in SPLITS:
            for rho in SELECTOR_RHOS:
                meta = cache_dir(pkey, split, rho) / 'input_hashes.json'
                rec = json.loads(meta.read_text(encoding='utf-8')) if meta.exists() else {}
                if (rec.get('T_sam'), rec.get('T_h')) != (thr['T_sam'], thr['T_h']):
                    stale.append(f's{split}/rho{rho:.2f}')
        if stale:
            problems.append(f'{pkey}: selector caches missing or built with other thresholds than '
                            f'T_sam {thr["T_sam"]}, T_h {thr["T_h"]} ({", ".join(stale[:4])}'
                            f'{" ..." if len(stale) > 4 else ""}); rerun --stage selector')
    if get_training_config(DATASET)['patch_size'] != PATCH:
        problems.append('BASE_TRAINING_CONFIG patch size is not 9; PATCH constant out of date')
    if require_cuda:
        try:
            import torch
            if not torch.cuda.is_available():
                problems.append('CUDA is not available in this Python (main_epg.py would silently train on CPU); '
                                'run from the base conda environment')
        except ImportError:
            problems.append('torch is not importable')
    return problems
