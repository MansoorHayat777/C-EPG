"""Sequential, resumable full-schedule E1/E2 experiment runner.

Run after selector-only caches exist. One GPU job runs at a time. Historical
results are never modified. Completed jobs require summary and pool validation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'study_2027'
METHODS = ('post_admission_min_score', 'count_matched_score',
           'conflict_removal_only', 'quota_preserving_competitive',
           'fixed_ids_independent_labels', 'class_count_matched_independent',
           'independent', 'pre_admission_competitive',
           'budget_proportional_independent', 'budget_uniform_independent',
           'budget_uncontested_independent')
# Label-blind class-budget controls (build_budget_controls.py) run through the
# existing class_count_matched_independent selector with a budget counts file.
BUDGET_CONTROLS = {m: m.replace('_independent', '_counts.npz') for m in METHODS
                   if m.startswith('budget_')}
SUITE_TAG = {'confirmation': '_conf', 'raw_data': '_raw'}


def suite_of(protocol_family, candidate_mask):
    if protocol_family == 'confirmation':
        return 'confirmation'
    return 'raw_data' if candidate_mask == 'raw_data' else None


def selector_cache_dir(dataset, split, rho, suite):
    base = OUT / 'results' / 'selector_only' if suite is None else (
        OUT / 'results' / 'extensions' / suite / 'selector_only')
    return base / dataset / f'split_{split}' / f'rho_{rho:.3f}'
DEFER_FLAG = OUT / 'DEFER_NEW_JOBS'
PATCH = {'MUUFL': 9, 'Trento': 7, 'Houston': 11}
DEFAULT_MODEL_SEED = 2026


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def git_head():
    try:
        return subprocess.check_output(['git', '-c', f'safe.directory={ROOT.as_posix()}',
                                        'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return 'unavailable'


def validate(output_dir, expected_selection):
    summary_path = output_dir / 'summary.json'
    mask_path = output_dir / 'epg_selection_mask.npy'
    labels_path = output_dir / 'epg_labels.npy'
    if not all(p.exists() for p in (summary_path, mask_path, labels_path)):
        return False, 'missing summary or EPG arrays'
    try:
        summary = json.loads(summary_path.read_text(encoding='utf-8'))
        if not (0 <= float(summary['oa']) <= 1 and 0 <= float(summary['aa']) <= 1
                and -1 <= float(summary['kappa']) <= 1):
            return False, 'invalid metrics'
        expected = np.load(expected_selection)
        actual_ids = np.flatnonzero(np.load(mask_path).ravel())
        actual_labels = np.load(labels_path).ravel()[actual_ids]
        if not np.array_equal(actual_ids, expected['selected_ids']):
            return False, 'selected IDs differ from cached selector analysis'
        if not np.array_equal(actual_labels, expected['selected_labels']):
            return False, 'selected labels differ from cached selector analysis'
    except (ValueError, KeyError, OSError) as exc:
        return False, str(exc)
    return True, 'summary and selected pool validated'


def run(dataset, split, rho, method, target_count, suite=None, model_seed=DEFAULT_MODEL_SEED):
    # Tags and commands for the default model seed are unchanged, so earlier
    # VALIDATED manifests keep their configuration hashes.
    seed_tag = '' if model_seed == DEFAULT_MODEL_SEED else f'_m{model_seed}'
    tag = (f'{dataset.lower()}_s{split}_r{int(round(rho * 1000)):03d}_{method}'
           f'{SUITE_TAG.get(suite, "")}{seed_tag}')
    protocol = f'{dataset}-Inductive-v1' + ('-confirmation' if suite == 'confirmation' else '')
    split_dir = ROOT / 'protocols' / protocol / f'split_{split}'
    cache_dir = selector_cache_dir(dataset, split, rho, suite)
    cache = cache_dir / 'candidate_scores.npz'
    expected = cache_dir / f'{method}_selection.npz'
    if suite is not None and cache.exists() and not expected.exists():
        print(f'SKIP {tag}: selector analysis did not produce this control', flush=True)
        return
    if not (cache.exists() and expected.exists()):
        raise FileNotFoundError(f'Run selector-only analysis first: {cache_dir}')
    command = [sys.executable, '-u', 'main_epg.py', '--dataset', dataset,
               '--patch-size', str(PATCH[dataset]), '--strict-inductive',
               '--seeds-path', str(split_dir / f'seeds_{dataset.lower()}.json'),
               '--random-seed', str(model_seed), '--experiment', tag, '--study-run',
               '--epg-selector', ('class_count_matched_independent'
                                  if method in BUDGET_CONTROLS else method),
               '--epg-topk', str(rho),
               '--epg-candidate-cache-in', str(cache), '--skip-visualization']
    if suite == 'raw_data':
        command.extend(['--candidate-mask', 'raw_data'])
    if method == 'count_matched_score':
        command.extend(['--epg-target-count', str(target_count)])
    if method == 'fixed_ids_independent_labels':
        command.extend(['--epg-fixed-ids-path', str(cache_dir / 'pre_admission_competitive_selection.npz')])
    if method == 'class_count_matched_independent':
        command.extend(['--epg-class-counts-path', str(cache_dir / 'pre_admission_competitive_selection.npz')])
    if method in BUDGET_CONTROLS:
        counts_file = cache_dir / BUDGET_CONTROLS[method]
        if not counts_file.exists():
            raise FileNotFoundError(f'Run build_budget_controls.py first: {counts_file}')
        command.extend(['--epg-class-counts-path', str(counts_file)])
    output_dir = OUT / 'results' / 'experiments' / tag / dataset
    manifest_dir = OUT / 'manifests'
    logs_dir = OUT / 'logs'
    manifest_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / f'{tag}.json'
    config = {'command': command, 'source_commit': git_head(),
              'source_hashes': {name: digest(ROOT / name) for name in (
                  'main_epg.py', 'epg_module.py', 'dataset_epg.py', 'train_epg.py',
                  'S2Enet.py', 'config_epg.py', 'study_2027/selectors/common.py')},
              'protocol_hashes': {p.name: digest(p) for p in (
                  split_dir / 'support_mask.mat', split_dir / 'test_mask.mat',
                  split_dir / f'seeds_{dataset.lower()}.json')},
              'candidate_cache_sha256': digest(cache)}
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding='utf-8'))
        if old['config_hash'] != config_hash:
            # A finished run stays valid when only source files changed (e.g. a new
            # dataset added to the loader) while the command, protocol and candidate
            # cache are identical; the manifest keeps the source hashes it ran with.
            same_run = all(old.get(k) == config[k] for k in
                           ('command', 'protocol_hashes', 'candidate_cache_sha256'))
            if old['status'] == 'VALIDATED' and same_run:
                okay, reason = validate(output_dir, expected)
                if okay:
                    print(f'SKIP {tag}: {reason} (validated under an earlier source '
                          f'revision; see manifest source_hashes)', flush=True)
                    return
            raise RuntimeError(f'Existing manifest has a different configuration: {manifest_path}')
        if old['status'] == 'VALIDATED':
            okay, reason = validate(output_dir, expected)
            if okay:
                print(f'SKIP {tag}: {reason}', flush=True)
                return
            raise RuntimeError(f'Previously validated job failed revalidation: {reason}')
        if output_dir.exists() and any(output_dir.iterdir()):
            raise RuntimeError(f'Incomplete job has outputs; inspect before safe restart: {output_dir}')
    elif output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(f'Output exists without manifest: {output_dir}')
    env = os.environ.copy()
    env[f'PGPL_{dataset.upper()}_SPLIT_DIR'] = str(split_dir)
    manifest = {**config, 'config_hash': config_hash, 'status': 'RUNNING',
                'started_utc': now(), 'finished_utc': None, 'exit_code': None,
                'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',
                'environment': {'python': sys.version, 'torch': torch.__version__,
                                'numpy': np.__version__, 'cuda': torch.version.cuda},
                'stdout_log': str((logs_dir / f'{tag}.stdout.log').relative_to(ROOT)),
                'stderr_log': str((logs_dir / f'{tag}.stderr.log').relative_to(ROOT)),
                'output_dir': str(output_dir.relative_to(ROOT))}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'RUN {tag}', flush=True)
    with open(logs_dir / f'{tag}.stdout.log', 'w', encoding='utf-8') as stdout, open(
            logs_dir / f'{tag}.stderr.log', 'w', encoding='utf-8') as stderr:
        process = subprocess.run(command, cwd=ROOT, env=env, stdout=stdout, stderr=stderr)
    manifest['exit_code'] = process.returncode
    manifest['finished_utc'] = now()
    okay, reason = validate(output_dir, expected) if process.returncode == 0 else (False, 'nonzero exit')
    manifest['status'] = 'VALIDATED' if okay else 'FAILED'
    manifest['validation'] = reason
    manifest['checkpoints'] = [str(p.relative_to(ROOT)) for p in
                               (OUT / 'models' / 'experiments' / tag / dataset).glob('*.pt')]
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    if not okay:
        raise RuntimeError(f'{tag}: {reason}; see {manifest_path}')
    print(f'VALIDATED {tag}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasets', default='MUUFL,Trento')
    parser.add_argument('--splits', default='42,123,2021,3407,9999')
    parser.add_argument('--rho', default='0.10')
    parser.add_argument('--methods', default='post_admission_min_score,count_matched_score,conflict_removal_only,quota_preserving_competitive')
    parser.add_argument('--protocol-family', choices=('original', 'confirmation'), default='original')
    parser.add_argument('--candidate-mask', choices=('submitted_gt', 'raw_data'), default='submitted_gt')
    parser.add_argument('--model-seeds', default=str(DEFAULT_MODEL_SEED),
                        help='Comma-separated model/training seeds; data split and selection unchanged.')
    parser.add_argument('--ignore-defer', action='store_true',
                        help='Run even if study_2027/DEFER_NEW_JOBS exists (used by the priority queue).')
    args = parser.parse_args()
    if DEFER_FLAG.exists() and not args.ignore_defer:
        # Checked before any job starts; never interrupts a running job.
        print(f'DEFERRED: {DEFER_FLAG.relative_to(ROOT)} exists; no new jobs started by this invocation. '
              'They will run later (rerun the same command; VALIDATED jobs are skipped).', flush=True)
        sys.exit(3)
    model_seeds = [int(x) for x in args.model_seeds.split(',')]
    methods = args.methods.split(',')
    if any(m not in METHODS for m in methods):
        raise ValueError('Unsupported method')
    if args.protocol_family == 'confirmation' and args.candidate_mask == 'raw_data':
        raise ValueError('Confirmation and raw-data checks are separate suites')
    suite = suite_of(args.protocol_family, args.candidate_mask)
    failures = []
    for dataset in args.datasets.split(','):
        for rho in [float(x) for x in args.rho.split(',')]:
            for split in [int(x) for x in args.splits.split(',')]:
                comp_path = (selector_cache_dir(dataset, split, rho, suite) /
                             'pre_admission_competitive_selection.npz')
                if not comp_path.exists():
                    msg = f'{dataset} split {split} rho {rho}: selector cache missing ({comp_path})'
                    print(f'FAILED: {msg}', flush=True)
                    failures.append(msg)
                    continue
                target = len(np.load(comp_path)['selected_ids'])
                for model_seed in model_seeds:
                    for method in methods:
                        try:
                            run(dataset, split, rho, method, target, suite, model_seed)
                        except (RuntimeError, FileNotFoundError) as exc:
                            print(f'FAILED: {exc}', flush=True)
                            failures.append(str(exc))
    if failures:
        print(f'{len(failures)} job(s) failed; see study_2027/manifests and logs', flush=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
