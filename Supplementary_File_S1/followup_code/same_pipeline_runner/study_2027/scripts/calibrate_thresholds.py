"""Label-free transfer of PGPL's published EPG thresholds to Augsburg.

PGPL publishes (T_sam, T_h) only for Houston2013, Trento and MUUFL
(config_epg.EPG_CONFIG_OVERRIDES, identical in official_pgpl_reference/config_epg.py)
and none for Augsburg. This script transfers them by matching quantiles of the two
EPG gate quantities. It is a documented choice made for the follow-up, not a PGPL
setting.

For a dataset, split 42 of <DS>-Inductive-v1, and the candidate domain of the
submitted protocol (gt-occupied pixels that are neither test pixels nor seeds; only
the occupancy of the support region is used, never its labels):
  1. normalise HSI and LiDAR exactly as EPG in strict-inductive mode
     (epg_module.compute_normalization_stats over valid & ~test, then
     normalize_with_stats) and L2-normalise spectra (build_epg_unit_vectors);
  2. for each class c with seed set S_c:
       a_c(x) = min over s in S_c of SAM(x, s)          (compute_sam_matrix)
       h_c(x) = min over s in S_c of ||h(x) - h(s)||_2  (independent minimum, as in
                                                         epg_sample_selection)
  3. a(x) = min_c a_c(x); c*(x) = argmin_c a_c(x) (lowest class id on ties);
     r(x) = h_{c*(x)}(x);
  4. q_sam = share of domain pixels with a(x) < T_sam; q_h = share with r(x) < T_h
     (strict inequalities, as the EPG gates).
q_sam and q_h are averaged over the three references, and Augsburg's thresholds are
set to tau_sam = Quantile(a_Augsburg, mean q_sam), tau_h = Quantile(r_Augsburg,
mean q_h) (numpy.quantile, linear interpolation, rounded to 4 decimals) on
Augsburg-Inductive-v1 split 42 with the same domain definition.
Inputs used: seed coordinates and their class, unlabeled spectra and elevations,
support/test occupancy. Test labels are never read.

Self-check: for each reference, the per-class EPG candidate sets and scores implied
by these quantities are compared with the cached EPG output for split 42 at
rho 0.10 (study_2027/results/selector_only/<DS>/split_42/rho_0.100); the run
stops if they differ.

Released-map protocol (Augsburg-Released-v1, amendment 2026-11-08, before any
Augsburg training run). The values above are calibrated on the pixel-stratified
domain, 99% of which are released TEST-map pixels, so they are used for the
pixel-stratified protocol only (config_epg.py). The released protocol gets its
own pair from the same transfer, using no released test pixel at all (neither
labels nor unlabelled inputs nor occupancy):
  references: label-blind raw-data domain (finite, nonzero HSI and finite LiDAR;
    --candidate-mask raw_data) of <DS>-Inductive-v1 split 42, minus test pixels
    and seeds, normalised over raw-valid non-test pixels, for Houston (2013),
    Trento and MUUFL (all three domains are formed from load_data alone, no
    frozen-file change), with each reference's published thresholds;
  target: the raw-data, non-test, non-seed domain of Augsburg-Released-v1
    split 42, normalised over raw-valid non-test pixels.
The released thresholds are passed to main_epg.py with --epg-t-sam / --epg-t-h
by run_dataset_expansion.py (config_epg.py is not changed). Self-check: MUUFL and
Trento raw-data quantities are compared with the cached raw_data EPG output
(study_2027/results/extensions/raw_data/selector_only/<DS>/split_42/rho_0.100).

Outputs (new files):
  study_2027/results/extensions/augsburg_calibration/*_normalization_stats.json
  study_2027/tables/extensions/augsburg_threshold_calibration.json
  study_2027/tables/extensions/augsburg_released_threshold_calibration.json
  study_2027/reports/THRESHOLD_CALIBRATION.md
CPU only.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from config_epg import get_epg_config  # noqa: E402
from dataset_epg import load_data  # noqa: E402
from epg_module import (build_epg_unit_vectors, compute_normalization_stats,  # noqa: E402
                        compute_sam_matrix, normalize_with_stats)
from generate_seeds import load_seeds_from_json  # noqa: E402

OUT = ROOT / 'study_2027'
REFERENCES = ('Houston', 'Trento', 'MUUFL')
TARGET = 'Augsburg'
SPLIT = 42
# epg_module.epg_sample_selection signature defaults (also in the official PGPL code,
# official_pgpl_reference/epg_module.py); used when a dataset has no override.
PGPL_FUNCTION_DEFAULTS = {'T_sam': 0.15, 'T_h': 0.75}
WORK = OUT / 'results' / 'extensions' / 'augsburg_calibration'
JSON_OUT = OUT / 'tables' / 'extensions' / 'augsburg_threshold_calibration.json'
REL_JSON_OUT = OUT / 'tables' / 'extensions' / 'augsburg_released_threshold_calibration.json'
REL_PROTOCOL = f'{TARGET}-Released-v1'
RAW_CACHE_ROOT = OUT / 'results' / 'extensions' / 'raw_data' / 'selector_only'
REPORT = OUT / 'reports' / 'THRESHOLD_CALIBRATION.md'
DECIMALS = 4


def gate_quantities(dataset, protocol, candidate_mask='submitted_gt'):
    """Per-pixel, per-class EPG gate quantities on the candidate domain."""
    split_dir = ROOT / 'protocols' / protocol / f'split_{SPLIT}'
    key = f'PGPL_{dataset.upper()}_SPLIT_DIR'
    previous = os.environ.get(key)
    os.environ[key] = str(split_dir)
    try:
        hsi, lidar, support, test, gt = load_data(dataset)
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous
    if candidate_mask == 'raw_data':
        valid = (np.all(np.isfinite(hsi), axis=2) & np.all(np.isfinite(lidar), axis=2)
                 & (np.linalg.norm(hsi, axis=2) > 0))
    else:
        valid = gt != 0  # occupancy only
    test_mask = test != 0
    seeds = load_seeds_from_json(str(split_dir / f'seeds_{dataset.lower()}.json'))
    gold = np.zeros_like(valid)
    for coords in seeds.values():
        for row, col in coords:
            gold[row, col] = True
    WORK.mkdir(parents=True, exist_ok=True)
    stats_path = WORK / f'{protocol}_split{SPLIT}_{candidate_mask}_normalization_stats.json'
    compute_normalization_stats(hsi, lidar, valid & ~test_mask, str(stats_path))
    hsi_n, lidar_n = normalize_with_stats(hsi, lidar, str(stats_path))
    # Reproduces epg_sample_selection line by line.
    lidar_cube = lidar_n[..., np.newaxis] if lidar_n.ndim == 2 else lidar_n
    lidar_cube = np.asarray(lidar_cube, dtype=np.float32)
    channels = lidar_cube.shape[-1]
    x_unit, all_coords = build_epg_unit_vectors(hsi_n, valid)
    h_all = lidar_cube[valid].reshape(-1, channels)
    h_range = float(np.linalg.norm(h_all.max(axis=0) - h_all.min(axis=0)))
    h_range = max(h_range, 1e-6)
    h_nt = lidar_cube[valid & ~test_mask].reshape(-1, channels)  # same, without test pixels (check only)
    h_range_non_test = max(float(np.linalg.norm(h_nt.max(axis=0) - h_nt.min(axis=0))), 1e-6)
    class_keys = list(seeds.keys())  # EPG iterates the seed file in this order
    class_ids = [int(k.split('_')[1]) for k in class_keys]
    angle = np.empty((len(all_coords), len(class_keys)), dtype=np.float32)
    height = np.empty_like(angle)
    for j, class_key in enumerate(class_keys):
        s_c, h_seed = [], []
        for row, col in np.array(seeds[class_key]):
            spectrum = hsi_n[row, col]
            norm = np.linalg.norm(spectrum)
            s_c.append(spectrum / norm if norm > 0 else spectrum)
            h_seed.append(lidar_cube[row, col].reshape(-1))
        s_c = np.array(s_c)
        h_seed = np.array(h_seed, dtype=np.float32)
        angle[:, j] = compute_sam_matrix(x_unit, s_c).min(axis=1)
        height[:, j] = np.linalg.norm(h_all[:, np.newaxis, :] - h_seed[np.newaxis, :, :],
                                      axis=2).min(axis=1)
    domain = (valid & ~gold & ~test_mask)[valid]
    return {'dataset': dataset, 'protocol': protocol, 'candidate_mask': candidate_mask,
            'class_ids': class_ids, 'angle': angle, 'height': height, 'domain': domain,
            'coords': all_coords, 'width': hsi.shape[1], 'h_range': h_range,
            'h_range_non_test': h_range_non_test,
            'n_valid': int(valid.sum()), 'n_test': int(test_mask.sum()),
            'n_seeds': int(gold.sum()), 'stats_path': stats_path}


def nearest_class(q):
    a = q['angle'][q['domain']]
    h = q['height'][q['domain']]
    order = np.argsort(q['class_ids'], kind='stable')  # ties -> lowest class id
    j_sorted = np.argmin(a[:, order], axis=1)
    j = order[j_sorted]
    return a[np.arange(len(a)), j], h[np.arange(len(h)), j], np.asarray(q['class_ids'])[j]


def shares(q, t_sam, t_h):
    a_min, r, _ = nearest_class(q)
    return {'q_sam': float(np.mean(a_min < t_sam)), 'q_h': float(np.mean(r < t_h)),
            'q_joint': float(np.mean((a_min < t_sam) & (r < t_h)))}


def per_class_pass(q, t_sam, t_h):
    """EPG candidates per class (both gates, candidate domain), as epg_sample_selection."""
    a, h = q['angle'][q['domain']], q['height'][q['domain']]
    passed = (a < t_sam) & (h < t_h)
    counts = {int(c): int(passed[:, j].sum()) for j, c in enumerate(q['class_ids'])}
    unique = int(passed.any(axis=1).sum())
    multi = int((passed.sum(axis=1) > 1).sum())
    return counts, unique, multi


def check_against_cache(q, cfg, cache_root=None):
    """Rebuild the EPG candidate cache from the gate quantities and compare exactly."""
    cache_root = OUT / 'results' / 'selector_only' if cache_root is None else cache_root
    cache_path = (cache_root / q['dataset'] / f'split_{SPLIT}'
                  / 'rho_0.100' / 'candidate_scores.npz')
    if not cache_path.exists():
        return f'no cache at {cache_path.relative_to(ROOT).as_posix()} (not compared)'
    ids, classes, scores = [], [], []
    width = q['width']
    for j, class_id in enumerate(q['class_ids']):
        a, h = q['angle'][:, j], q['height'][:, j]
        passed = (a < cfg['T_sam']) & (h < cfg['T_h']) & q['domain']
        local = np.flatnonzero(passed)
        if len(local) == 0:
            continue
        score = (a / (np.pi / 2)) + cfg['lambda_epg'] * (h / q['h_range'])
        coords = q['coords'][local]
        ids.append(coords[:, 0].astype(np.int64) * width + coords[:, 1])
        classes.append(np.full(len(local), class_id, dtype=np.int64))
        scores.append(score[local].astype(np.float64))
    cached = np.load(cache_path)
    same = (np.array_equal(np.concatenate(ids), cached['candidate_ids'])
            and np.array_equal(np.concatenate(classes), cached['candidate_class_ids'])
            and np.array_equal(np.concatenate(scores), cached['reliability_scores']))
    stats_cached = cache_path.parent / 'normalization_stats.json'
    same_stats = (json.loads(stats_cached.read_text()) == json.loads(q['stats_path'].read_text())
                  if stats_cached.exists() else None)
    if not same:
        raise AssertionError(f'{q["dataset"]}: gate quantities do not reproduce {cache_path}')
    return (f'identical to {cache_path.relative_to(ROOT).as_posix()} '
            f'({len(cached["candidate_ids"])} candidate pairs; normalization stats '
            f'{"identical" if same_stats else "not compared" if same_stats is None else "DIFFER"})')


def main():
    global WORK, JSON_OUT, REPORT, REL_JSON_OUT
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    # Redirects for verification reruns; the defaults are the documented outputs.
    parser.add_argument('--work-dir', default=str(WORK))
    parser.add_argument('--json-out', default=str(JSON_OUT))
    parser.add_argument('--released-json-out', default=str(REL_JSON_OUT))
    parser.add_argument('--report', default=str(REPORT))
    args = parser.parse_args()
    WORK, JSON_OUT, REPORT = Path(args.work_dir), Path(args.json_out), Path(args.report)
    REL_JSON_OUT = Path(args.released_json_out)
    refs = {}
    for ds in REFERENCES:
        cfg = get_epg_config(ds)
        q = gate_quantities(ds, f'{ds}-Inductive-v1')
        refs[ds] = {'cfg': cfg, 'q': q, 'shares': shares(q, cfg['T_sam'], cfg['T_h']),
                    'cache_check': check_against_cache(q, cfg)}
        print(ds, refs[ds]['shares'], refs[ds]['cache_check'], flush=True)
    q_sam = float(np.mean([refs[d]['shares']['q_sam'] for d in REFERENCES]))
    q_h = float(np.mean([refs[d]['shares']['q_h'] for d in REFERENCES]))
    aug = gate_quantities(TARGET, f'{TARGET}-Inductive-v1')
    a_min, r, _ = nearest_class(aug)
    tau_sam_exact = float(np.quantile(a_min, q_sam))
    tau_h_exact = float(np.quantile(r, q_h))
    tau_sam, tau_h = round(tau_sam_exact, DECIMALS), round(tau_h_exact, DECIMALS)
    realized = shares(aug, tau_sam, tau_h)
    rel = gate_quantities(TARGET, f'{TARGET}-Released-v1', 'raw_data')
    rel_realized = shares(rel, tau_sam, tau_h)

    # Sensitivity: thresholds implied by each reference alone and by Trento + MUUFL.
    variants = {f'{d} only': (refs[d]['shares']['q_sam'], refs[d]['shares']['q_h']) for d in REFERENCES}
    variants['Trento + MUUFL mean'] = tuple(float(np.mean([refs[d]['shares'][k] for d in ('Trento', 'MUUFL')]))
                                           for k in ('q_sam', 'q_h'))
    sens = {name: {'q_sam': qs, 'q_h': qh, 'tau_sam': round(float(np.quantile(a_min, qs)), DECIMALS),
                   'tau_h': round(float(np.quantile(r, qh)), DECIMALS)} for name, (qs, qh) in variants.items()}
    # Threshold pairs evaluated on Augsburg (pixel protocol, split 42).
    pairs = {'calibrated (this transfer)': (tau_sam, tau_h),
             'PGPL function defaults (no override)': (PGPL_FUNCTION_DEFAULTS['T_sam'], PGPL_FUNCTION_DEFAULTS['T_h'])}
    for d in REFERENCES:
        pairs[f'{d} values copied unchanged'] = (refs[d]['cfg']['T_sam'], refs[d]['cfg']['T_h'])
    on_aug = {}
    for name, (ts, th) in pairs.items():
        counts, unique, multi = per_class_pass(aug, ts, th)
        rcounts, runique, rmulti = per_class_pass(rel, ts, th)
        on_aug[name] = {'T_sam': ts, 'T_h': th, **shares(aug, ts, th),
                        'candidates_per_class': counts, 'unique_candidates': unique,
                        'multi_claimed_candidates': multi,
                        'released_raw_data': {**shares(rel, ts, th), 'candidates_per_class': rcounts,
                                              'unique_candidates': runique, 'multi_claimed_candidates': rmulti}}
    record = {
        'note': 'Label-free quantile transfer of PGPL thresholds to Augsburg; a documented follow-up choice, not a PGPL setting.',
        'split': SPLIT,
        'references': {d: {'T_sam': refs[d]['cfg']['T_sam'], 'T_h': refs[d]['cfg']['T_h'],
                           'lambda_epg': refs[d]['cfg']['lambda_epg'],
                           'domain_pixels': int(refs[d]['q']['domain'].sum()),
                           'seeds': refs[d]['q']['n_seeds'], **refs[d]['shares'],
                           'cache_check': refs[d]['cache_check']} for d in REFERENCES},
        'mean_q_sam': q_sam, 'mean_q_h': q_h,
        'augsburg': {'domain_pixels': int(aug['domain'].sum()), 'seeds': aug['n_seeds'],
                     'tau_sam_exact': tau_sam_exact, 'tau_h_exact': tau_h_exact,
                     'tau_sam': tau_sam, 'tau_h': tau_h, 'realized_on_pixel_protocol': realized,
                     'realized_on_released_raw_data': rel_realized,
                     'released_domain_pixels': int(rel['domain'].sum()),
                     'a_quantiles': {str(p): float(np.quantile(a_min, p)) for p in (0.01, 0.05, 0.1, 0.25, 0.5)},
                     'r_quantiles': {str(p): float(np.quantile(r, p)) for p in (0.1, 0.25, 0.5, 0.75, 0.9)}},
        'sensitivity': sens, 'threshold_pairs_on_augsburg': on_aug,
    }
    JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(record, indent=2), encoding='utf-8')
    del refs, aug
    rel_record = calibrate_released(rel, pairs)
    REL_JSON_OUT.parent.mkdir(parents=True, exist_ok=True)
    REL_JSON_OUT.write_text(json.dumps(rel_record, indent=2), encoding='utf-8')
    # The setting actually used by main_epg.py / the selector analysis for Augsburg.
    try:
        aug_cfg = get_epg_config(TARGET)
        config_values = (aug_cfg['T_sam'], aug_cfg['T_h'])
    except KeyError:
        config_values = None
    write_report(record, config_values, rel_record)
    r = rel_record['released']
    print(f'pixel protocol: tau_sam = {tau_sam}, tau_h = {tau_h}; config_epg Augsburg (T_sam, T_h) = '
          f'{config_values}; released protocol: tau_sam = {r["tau_sam"]}, tau_h = {r["tau_h"]}; wrote '
          f'{_rel(JSON_OUT)}, {_rel(REL_JSON_OUT)} and {_rel(REPORT)}')


def calibrate_released(rel, pixel_pairs):
    """Separate thresholds for Augsburg-Released-v1 (see module docstring). `rel` holds the gate
    quantities on its raw-data domain (valid & ~test & ~seeds of split 42); no test pixel enters."""
    refs = {}
    for ds in REFERENCES:
        cfg = get_epg_config(ds)
        q = gate_quantities(ds, f'{ds}-Inductive-v1', 'raw_data')
        refs[ds] = {'T_sam': cfg['T_sam'], 'T_h': cfg['T_h'], 'lambda_epg': cfg['lambda_epg'],
                    'domain_pixels': int(q['domain'].sum()), 'valid_pixels': q['n_valid'],
                    'test_pixels': q['n_test'], 'seeds': q['n_seeds'], **shares(q, cfg['T_sam'], cfg['T_h']),
                    'cache_check': check_against_cache(q, cfg, RAW_CACHE_ROOT)}
        print('released reference', ds, {k: refs[ds][k] for k in ('q_sam', 'q_h')}, refs[ds]['cache_check'],
              flush=True)
        del q
    q_sam = float(np.mean([refs[d]['q_sam'] for d in REFERENCES]))
    q_h = float(np.mean([refs[d]['q_h'] for d in REFERENCES]))
    a_min, r, _ = nearest_class(rel)
    tau_sam_exact, tau_h_exact = float(np.quantile(a_min, q_sam)), float(np.quantile(r, q_h))
    tau_sam, tau_h = round(tau_sam_exact, DECIMALS), round(tau_h_exact, DECIMALS)
    variants = {f'{d} only': (refs[d]['q_sam'], refs[d]['q_h']) for d in REFERENCES}
    variants['Trento + MUUFL mean'] = tuple(float(np.mean([refs[d][k] for d in ('Trento', 'MUUFL')]))
                                           for k in ('q_sam', 'q_h'))
    sens = {name: {'q_sam': qs, 'q_h': qh, 'tau_sam': round(float(np.quantile(a_min, qs)), DECIMALS),
                   'tau_h': round(float(np.quantile(r, qh)), DECIMALS)} for name, (qs, qh) in variants.items()}
    on_rel = {}
    for name, (ts, th) in {'released calibration (this transfer)': (tau_sam, tau_h),
                           'pixel-protocol calibration (superseded for this protocol)':
                               pixel_pairs['calibrated (this transfer)']}.items():
        counts, unique, multi = per_class_pass(rel, ts, th)
        on_rel[name] = {'T_sam': ts, 'T_h': th, **shares(rel, ts, th), 'candidates_per_class': counts,
                        'unique_candidates': unique, 'multi_claimed_candidates': multi}
    return {
        'note': ('Label-free quantile transfer of PGPL thresholds to the Augsburg released-map protocol '
                 '(Augsburg-Released-v1); a documented follow-up choice, not a PGPL setting. No released test '
                 'pixel is used: domains are raw-data, non-test, non-seed pixels, and normalisation statistics '
                 'are computed over raw-valid non-test pixels.'),
        'amendment': '2026-11-08, before any Augsburg training run; replaces the pixel-protocol values for this protocol',
        'split': SPLIT, 'candidate_mask': 'raw_data',
        'references': refs, 'mean_q_sam': q_sam, 'mean_q_h': q_h,
        'released': {'protocol': REL_PROTOCOL, 'domain_pixels': int(rel['domain'].sum()),
                     'valid_pixels': rel['n_valid'], 'test_pixels_excluded': rel['n_test'], 'seeds': rel['n_seeds'],
                     'tau_sam_exact': tau_sam_exact, 'tau_h_exact': tau_h_exact,
                     'tau_sam': tau_sam, 'tau_h': tau_h, 'realized': shares(rel, tau_sam, tau_h),
                     'normalization_stats': _rel(rel['stats_path']),
                     'a_quantiles': {str(p): float(np.quantile(a_min, p)) for p in (0.01, 0.05, 0.1, 0.25, 0.5)},
                     'r_quantiles': {str(p): float(np.quantile(r, p)) for p in (0.1, 0.25, 0.5, 0.75, 0.9)}},
        'sensitivity': sens, 'threshold_pairs_on_released': on_rel,
        'h_range_check': {'all_valid': rel['h_range'], 'valid_non_test': rel['h_range_non_test'],
                          'identical': rel['h_range'] == rel['h_range_non_test']},
        'used_by': ('run_dataset_expansion.py / expansion_lib.py pass these values to main_epg.py with '
                    '--epg-t-sam / --epg-t-h for every released-protocol job and record them in each manifest; '
                    'config_epg.py keeps the pixel-protocol values'),
    }


def _rel(path):
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def write_report(rec, config_values=None, rel=None):
    a = rec['augsburg']
    if config_values is None:
        config_line = ('**Configuration check: FAILED.** `config_epg.EPG_CONFIG_OVERRIDES` has no Augsburg '
                       'entry, so no run can use these values yet.\n')
    elif (config_values[0], config_values[1]) == (a['tau_sam'], a['tau_h']):
        config_line = (f'**Configuration check.** `config_epg.py` (`EPG_CONFIG_OVERRIDES[\'Augsburg\']`) holds '
                       f'exactly these values: T_sam = {config_values[0]}, T_h = {config_values[1]}. They are used '
                       'by the pixel-stratified protocol (Augsburg-Inductive-v1) only. The released-map protocol '
                       '(Augsburg-Released-v1) uses its own pair, derived in the separate section at the end of this '
                       'file and passed on the command line; no other threshold was tried in a training run.\n')
    else:
        config_line = (f'**Configuration check: MISMATCH.** `config_epg.py` holds T_sam = {config_values[0]}, '
                       f'T_h = {config_values[1]}, but this derivation gives T_sam = {a["tau_sam"]}, '
                       f'T_h = {a["tau_h"]}. Resolve before any Augsburg run.\n')
    L = ['# Augsburg EPG thresholds: label-free transfer from PGPL\'s published values\n',
         'Generated by `study_2027/scripts/calibrate_thresholds.py`; numbers also in '
         '`study_2027/tables/extensions/augsburg_threshold_calibration.json`.\n',
         '**Status.** PGPL publishes EPG thresholds (T_sam, T_h) for Houston2013, Trento and MUUFL only '
         '(`config_epg.EPG_CONFIG_OVERRIDES`, identical in `official_pgpl_reference/config_epg.py`). '
         f'The Augsburg values below (T_sam = {a["tau_sam"]}, T_h = {a["tau_h"]}; pixel-stratified protocol, '
         'Augsburg-Inductive-v1) and the separate released-protocol values in the last section are our documented '
         'choice, derived by the rule in this file before any Augsburg training run. They are not a PGPL setting '
         'and must be reported as such.\n',
         config_line,
         '## Rule\n',
         'For each dataset we use split 42 of `<DS>-Inductive-v1` and the candidate domain of the submitted '
         'protocol: pixels in the ground-truth occupancy that are neither test pixels nor seeds (occupancy '
         'only; the labels of these pixels are not read). HSI and LiDAR are normalised exactly as EPG does '
         'in strict-inductive mode (statistics over valid, non-test pixels), using EPG\'s own functions. For a '
         'pixel x and a class c with seed set S_c:\n',
         '- a_c(x) = min over seeds of the spectral angle (`compute_sam_matrix` on L2-normalised spectra);',
         '- h_c(x) = min over seeds of the Euclidean elevation residual of the normalised LiDAR channels '
         '(an independent minimum, as in `epg_sample_selection`);',
         '- a(x) = min_c a_c(x), c*(x) its arg-min (lowest class id on ties), r(x) = h_{c*(x)}(x).\n',
         'q_sam is the share of domain pixels with a(x) < T_sam and q_h the share with r(x) < T_h, at the '
         'dataset\'s published thresholds. We average q_sam and q_h over the three references and set '
         'Augsburg\'s T_sam and T_h to those quantiles of a and r on Augsburg-Inductive-v1 split 42 '
         '(numpy.quantile, linear interpolation, rounded to 4 decimals). Inputs: seed coordinates and '
         'their class, unlabelled spectra and elevations, support/test occupancy. No test label is read.\n',
         '**Self-check.** For each reference the per-class candidate sets and scores implied by these '
         'quantities at the published thresholds were compared with the cached EPG output for split 42, '
         'rho 0.10. Result: ' + '; '.join(f'{d}: {v["cache_check"]}' for d, v in rec['references'].items()) + '.\n',
         '## Reference shares\n',
         '| dataset | T_sam (rad) | T_h (z units) | domain pixels | seeds | q_sam | q_h | joint (both gates for c*) |',
         '|---|---|---|---|---|---|---|---|']
    for d, v in rec['references'].items():
        L.append(f'| {d} | {v["T_sam"]} | {v["T_h"]} | {v["domain_pixels"]} | {v["seeds"]} | '
                 f'{v["q_sam"]:.4f} | {v["q_h"]:.4f} | {v["q_joint"]:.4f} |')
    L.append(f'| **mean** | | | | | **{rec["mean_q_sam"]:.4f}** | **{rec["mean_q_h"]:.4f}** | |')
    L += ['\n## Augsburg result\n',
          f'- Domain: {a["domain_pixels"]} pixels (Augsburg-Inductive-v1 split 42), {a["seeds"]} seeds.',
          f'- T_sam = Quantile(a, {rec["mean_q_sam"]:.4f}) = {a["tau_sam_exact"]:.6f} -> **{a["tau_sam"]} rad** '
          f'({a["tau_sam"] * 180 / np.pi:.2f} deg).',
          f'- T_h = Quantile(r, {rec["mean_q_h"]:.4f}) = {a["tau_h_exact"]:.6f} -> **{a["tau_h"]}** (z-score units of the DSM).',
          f'- Realised shares after rounding (pixel protocol): q_sam {a["realized_on_pixel_protocol"]["q_sam"]:.4f}, '
          f'q_h {a["realized_on_pixel_protocol"]["q_h"]:.4f}, joint {a["realized_on_pixel_protocol"]["q_joint"]:.4f}.',
          f'- Same thresholds on the released-map protocol (Augsburg-Released-v1 split 42, label-blind raw-data '
          f'domain, {a["released_domain_pixels"]} pixels, its own normalisation): q_sam '
          f'{a["realized_on_released_raw_data"]["q_sam"]:.4f}, q_h {a["realized_on_released_raw_data"]["q_h"]:.4f}. '
          'For information only: 99.0% of the pixel-protocol domain above (61,981 of 62,601 pixels) lies in the '
          'released testing map, so these values are NOT used for the released-map protocol; it has its own '
          'calibration (last section).',
          '- Distribution of a on Augsburg (rad), quantiles: ' + ', '.join(f'{k}: {v:.4f}' for k, v in a['a_quantiles'].items()) + '.',
          '- Distribution of r on Augsburg, quantiles: ' + ', '.join(f'{k}: {v:.4f}' for k, v in a['r_quantiles'].items()) + '.\n',
          '## Threshold pairs evaluated on Augsburg (split 42)\n',
          'Candidates are EPG candidates per class (both gates, candidate domain), the quantity Top-K '
          'is applied to. "Multi-claimed" counts pixels that pass both gates for more than one class.\n',
          '| thresholds | T_sam | T_h | q_sam | q_h | candidates per class (1..7) | unique | multi-claimed | released: unique / multi-claimed |',
          '|---|---|---|---|---|---|---|---|---|']
    for name, v in rec['threshold_pairs_on_augsburg'].items():
        cc = ', '.join(str(v['candidates_per_class'][k]) for k in sorted(v['candidates_per_class'], key=int))
        rr = v['released_raw_data']
        L.append(f'| {name} | {v["T_sam"]} | {v["T_h"]} | {v["q_sam"]:.4f} | {v["q_h"]:.4f} | {cc} | '
                 f'{v["unique_candidates"]} | {v["multi_claimed_candidates"]} | '
                 f'{rr["unique_candidates"]} / {rr["multi_claimed_candidates"]} |')
    L += ['\nPGPL\'s function defaults (T_sam 0.15, T_h 0.75) are the `epg_sample_selection` signature '
          'defaults in the official code; PGPL itself overrides them for every dataset it reports.\n',
          '## Sensitivity of the transferred values to the reference set\n',
          '| reference shares used | q_sam | q_h | T_sam | T_h |', '|---|---|---|---|---|']
    for name, v in rec['sensitivity'].items():
        L.append(f'| {name} | {v["q_sam"]:.4f} | {v["q_h"]:.4f} | {v["tau_sam"]} | {v["tau_h"]} |')
    L += ['\nThe main values use the mean over all three references, fixed before any Augsburg run. '
          'The rows above are reported only to show how much the choice of references moves the values; '
          'they were not used to pick the thresholds.\n']
    if rel is not None:
        L += released_report_lines(rel)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text('\n'.join(L) + '\n', encoding='utf-8')


def released_report_lines(rel):
    r = rel['released']
    L = ['\n---\n',
         '# Released-map protocol (Augsburg-Released-v1): separate thresholds\n',
         f'**Amendment ({rel["amendment"]}).** The values above were calibrated on the pixel-stratified split-42 '
         'domain, and 99.0% of that domain (61,981 of 62,601 pixels) lies in the released testing map. Using them '
         'for the released-map protocol would have chosen its EPG hyperparameters from the unlabelled inputs '
         '(spectra, DSM) and the occupancy of its own test pixels. The released-map protocol therefore gets its own '
         f'pair, **T_sam = {r["tau_sam"]} rad ({r["tau_sam"] * 180 / np.pi:.2f} deg), T_h = {r["tau_h"]}**, derived '
         'by the same label-free transfer without any released test pixel: no test label, no test spectrum or '
         'elevation, no test occupancy.\n',
         '**Where the values are used.** `config_epg.py` is unchanged and keeps the pixel-protocol values. '
         '`run_dataset_expansion.py` / `expansion_lib.py` pass the released values to `main_epg.py` with '
         '`--epg-t-sam` / `--epg-t-h` for every released-protocol job, record them in each run manifest, and the '
         'released selector-only caches (`study_2027/results/extensions/augsburg_released/`) record them in '
         '`input_hashes.json`. Numbers: `study_2027/tables/extensions/augsburg_released_threshold_calibration.json`.\n',
         '## Rule (released protocol)\n',
         '- **Domain on every dataset:** the label-blind raw-data mask (finite, nonzero HSI and finite LiDAR; the '
         '`--candidate-mask raw_data` mask of `main_epg.py`) of split 42, minus test pixels and seeds. Normalisation '
         'statistics are computed over raw-valid non-test pixels, as EPG does in strict-inductive mode with that mask.',
         '- **References:** Houston (2013), Trento and MUUFL, split 42 of `<DS>-Inductive-v1`, each at its published '
         'thresholds. All three raw-data domains are formed with `load_data` and the mask above; no frozen file was '
         'changed. Gate quantities a(x), r(x) and the shares q_sam, q_h are defined exactly as in the pixel section.',
         '- **Target:** the raw-data, non-test, non-seed domain of Augsburg-Released-v1 split 42 (released testing map '
         'excluded; the released training map minus seeds and the unlabelled pixels remain; their labels are not read).',
         '- T_sam and T_h are the quantiles of a and r on that target domain at the mean reference shares '
         '(numpy.quantile, linear interpolation, rounded to 4 decimals).\n',
         '**Self-check.** ' + '; '.join(f'{d}: {v["cache_check"]}' for d, v in rel['references'].items()) + '.\n',
         '## Reference shares (raw-data domains)\n',
         '| dataset | T_sam (rad) | T_h (z units) | raw-valid pixels | test pixels excluded | domain pixels | seeds | '
         'q_sam | q_h | joint |',
         '|---|---|---|---|---|---|---|---|---|---|']
    for d, v in rel['references'].items():
        L.append(f'| {d} | {v["T_sam"]} | {v["T_h"]} | {v["valid_pixels"]} | {v["test_pixels"]} | '
                 f'{v["domain_pixels"]} | {v["seeds"]} | {v["q_sam"]:.4f} | {v["q_h"]:.4f} | {v["q_joint"]:.4f} |')
    L.append(f'| **mean** | | | | | | | **{rel["mean_q_sam"]:.4f}** | **{rel["mean_q_h"]:.4f}** | |')
    L += ['\n## Released-protocol result\n',
          f'- Domain: {r["domain_pixels"]} pixels (Augsburg-Released-v1 split 42: {r["valid_pixels"]} raw-valid pixels '
          f'minus {r["test_pixels_excluded"]} released-test pixels and {r["seeds"]} seeds).',
          f'- T_sam = Quantile(a, {rel["mean_q_sam"]:.4f}) = {r["tau_sam_exact"]:.6f} -> **{r["tau_sam"]} rad** '
          f'({r["tau_sam"] * 180 / np.pi:.2f} deg).',
          f'- T_h = Quantile(r, {rel["mean_q_h"]:.4f}) = {r["tau_h_exact"]:.6f} -> **{r["tau_h"]}** (z-score units '
          'of the DSM).',
          f'- Realised shares after rounding: q_sam {r["realized"]["q_sam"]:.4f}, q_h {r["realized"]["q_h"]:.4f}, '
          f'joint {r["realized"]["q_joint"]:.4f}.',
          '- Distribution of a (rad), quantiles: ' + ', '.join(f'{k}: {v:.4f}' for k, v in r['a_quantiles'].items()) + '.',
          '- Distribution of r, quantiles: ' + ', '.join(f'{k}: {v:.4f}' for k, v in r['r_quantiles'].items()) + '.\n',
          '| thresholds on the released domain | T_sam | T_h | q_sam | q_h | candidates per class (1..7) | unique | '
          'multi-claimed |', '|---|---|---|---|---|---|---|---|']
    for name, v in rel['threshold_pairs_on_released'].items():
        cc = ', '.join(str(v['candidates_per_class'][k]) for k in sorted(v['candidates_per_class'], key=int))
        L.append(f'| {name} | {v["T_sam"]} | {v["T_h"]} | {v["q_sam"]:.4f} | {v["q_h"]:.4f} | {cc} | '
                 f'{v["unique_candidates"]} | {v["multi_claimed_candidates"]} |')
    L += ['\n## Sensitivity of the released values to the reference set\n',
          '| reference shares used | q_sam | q_h | T_sam | T_h |', '|---|---|---|---|---|']
    for name, v in rel['sensitivity'].items():
        L.append(f'| {name} | {v["q_sam"]:.4f} | {v["q_h"]:.4f} | {v["tau_sam"]} | {v["tau_h"]} |')
    L += ['\nThe released values use the mean over all three references, as for the pixel protocol; the rows above '
          'were not used to pick them.\n',
          f'**Score scale check.** Inside the frozen EPG code, `epg_sample_selection` scales the elevation term of the '
          'candidate score (not the gates) by h_range, the norm of max - min of the normalised DSM over all valid '
          'pixels, test pixels included. On Augsburg-Released-v1 the DSM maximum and minimum both lie outside the '
          f'testing map: h_range is {rel["h_range_check"]["all_valid"]:.6f} over all valid pixels and '
          f'{rel["h_range_check"]["valid_non_test"]:.6f} over valid non-test pixels '
          f'({"identical" if rel["h_range_check"]["identical"] else "DIFFERENT"}), so released test pixels do not '
          'affect the candidate scores either. (Normalisation statistics exclude test pixels and do not depend on the '
          'seeds, so this holds for all five released splits.)\n']
    return L


if __name__ == '__main__':
    main()
