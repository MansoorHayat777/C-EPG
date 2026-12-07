"""Augsburg dataset expansion: CPU selector-only stage and sequential GPU stages.

Two clearly separated protocols (see expansion_lib.PROTOCOLS):
  pixel    Augsburg-Inductive-v1, pixel-stratified 80/20, submitted GT-occupied candidates,
           EPG thresholds from config_epg.py (T_sam 0.3057, T_h 0.4603)
  released Augsburg-Released-v1, released (geographically separated) train/test maps,
           label-blind raw-data candidates (--candidate-mask raw_data), tag suffix _rel,
           its own EPG thresholds calibrated without any released test pixel
           (augsburg_released_threshold_calibration.json), passed to main_epg.py with
           --epg-t-sam / --epg-t-h and recorded in every manifest

Stage "selector" (CPU, no training):
  EPG candidate extraction and every selector of run_selector_analysis.METHODS on
  cached costs, plus the three label-blind budget controls built by
  build_budget_controls.build, for both protocols, rho 0.05 and 0.10, all five
  splits. Writes caches under study_2027/results/extensions/augsburg_{pixel,released}/
  and the tables
    study_2027/tables/extensions/augsburg_{pixel,released}_SELECTOR_ONLY.csv
    study_2027/tables/extensions/augsburg_{pixel,released}_BUDGET_CONTROLS_SELECTOR_ONLY.csv
  Rerunning verifies existing caches and selections against their input hashes.

Stage "grid" (GPU, strictly sequential, resumable): model seed 2026, every method of
  expansion_lib.DOWNSTREAM_METHODS (pre_admission_competitive, independent,
  post_admission_min_score, class_count_matched_independent, three budget controls),
  rho 0.10 then 0.05, pixel then released, split-major. 140 jobs.
Stage "seeds" (GPU, final, separate): model seeds 1337 and 3407 for
  pre_admission_competitive, post_admission_min_score, class_count_matched_independent and
  all three label-blind budget controls at rho 0.10 in both protocols (120 jobs; tags with the
  _m<seed> suffix, as in run_critical_experiments.py; the proportional and uniform budgets were
  added on 2026-11-08 by user decision, before any Augsburg run).
Stage "downstream" (the default): "grid", then "seeds".
  Both GPU stages use run_critical_experiments.py's manifest/validation scheme
  (manifests in study_2027/manifests, logs in study_2027/logs, tags
  augsburg_s<split>_r<rho*1000:03d>_<method>[_rel][_m<seed>]; patch size 9). VALIDATED jobs
  are skipped on rerun; a control that cannot be constructed on a split is skipped. After
  the jobs, analyze_dataset_expansion.py refreshes study_2027/reports/AUGSBURG_DOWNSTREAM.md.

Preflight (always first, before any waiting): test.py names the Augsburg classes (apply
  study_2027/pending_patches/test.py.patch first), config_epg's pixel thresholds equal
  the pixel calibration, the released calibration exists, every selector cache records the
  thresholds of its protocol, patch size 9, CUDA present (unless --allow-cpu). Any problem
  exits with code 2 at once.

  --dry-run          print the commands only (no manifests, no processes); on Windows
                     the commands and environment lines are PowerShell syntax
  --wait-for-queue   after the preflight, wait until no Python process running
                     run_class_budget_priority_queue.py, run_round3_experiments.py,
                     run_critical_experiments.py (or main_epg.py) is alive AND no RUNNING
                     manifest has a stdout log modified in the last 10 minutes, confirmed over
                     4 checks 30 s apart; then preflight again and start.
  --wait-only        for use while the queue still runs (test.py must not be patched yet):
                     preflight that accepts an unpatched test.py if the pending patch applies
                     cleanly (`git apply --check`), wait for the queue as above, print the next
                     commands and exit 0. Start nothing.
  study_2027/DEFER_NEW_JOBS is honoured like run_critical_experiments.py
  (--ignore-defer overrides).

Examples (repository root):
  python study_2027/scripts/run_dataset_expansion.py --stage selector
  python study_2027/scripts/run_dataset_expansion.py --dry-run
  python study_2027/scripts/run_dataset_expansion.py --wait-only
  python study_2027/scripts/run_dataset_expansion.py --wait-for-queue
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import expansion_lib as xl  # noqa: E402

DEFER_FLAG = xl.OUT / 'DEFER_NEW_JOBS'
PATCH_REL = 'study_2027/pending_patches/test.py.patch'


def parse_list(text, cast):
    return [cast(x.strip()) for x in text.split(',') if x.strip()]


def stage_selector(protocols, splits, rhos):
    summary = []
    for pkey in protocols:
        thr = xl.thresholds(pkey)
        print(f'[selector] {pkey}: T_sam {thr["T_sam"]}, T_h {thr["T_h"]} ({thr["source"]})', flush=True)
        rows, brows = [], []
        for rho in rhos:
            for split in splits:
                print(f'[selector] {pkey} split {split} rho {rho:.2f}', flush=True)
                r, cell, gt = xl.evaluate(pkey, split, rho)
                rows.extend(r)
                brows.extend(xl.build_budgets(pkey, split, rho, gt))
                summary.append(cell)
        xl.write_csv(xl.selector_table(pkey), rows)
        xl.write_csv(xl.budget_table(pkey), brows)
        print(f'Wrote {len(rows)} rows to {xl.selector_table(pkey).relative_to(xl.ROOT)} and '
              f'{len(brows)} rows to {xl.budget_table(pkey).relative_to(xl.ROOT)}', flush=True)
    print('\nCELL SUMMARY (candidates, contested, pools; contested among admitted in brackets)')
    for c in summary:
        pools = ', '.join(f'{k}={v["size"]} [{v["contested_among_admitted"]}]' for k, v in c['pools'].items()
                          if k in xl.DOWNSTREAM_METHODS or k == 'quota_preserving_competitive')
        print(f"{c['protocol']:8s} s{c['split']:<5d} rho {c['rho']:.2f}: domain {c['candidate_domain_pixels']}, "
              f"pairs {c['candidate_pairs']}, unique {c['unique_candidates']}, contested {c['contested_candidates']}, "
              f"test-in-candidates {c['test_candidates']}; {pools}")
    return summary


def grid_jobs(protocols, splits, rhos, methods):
    """Stage 'grid': (protocol, split, rho, method, model seed 2026), per rho, per protocol, split-major."""
    return [(p, s, r, m, xl.MODEL_SEED) for r in rhos for p in protocols for s in splits for m in methods]


def seed_jobs(protocols, splits, model_seeds, methods=xl.SEED_STAGE_METHODS, rhos=xl.SEED_STAGE_RHOS):
    """Stage 'seeds': the replicate model seeds for SEED_STAGE_METHODS at rho 0.10, per seed, per protocol."""
    return [(p, s, r, m, seed) for r in rhos for seed in model_seeds if seed != xl.MODEL_SEED
            for p in protocols for s in splits for m in methods]


def report_preflight(problems, when):
    if not problems:
        print(f'Preflight ({when}): OK', flush=True)
        return False
    print(f'PREFLIGHT FAILED ({when}); no job started:', flush=True)
    for p in problems:
        print(f'  - {p}', flush=True)
    return True


def dry_run(stages):
    problems = xl.preflight(require_cuda=False)
    print('Preflight (dry run, CUDA not checked): ' + ('OK' if not problems else 'PROBLEMS'))
    for p in problems:
        print(f'  - {p}')
    shell = 'PowerShell' if os.name == 'nt' else 'POSIX shell'
    print(f'Commands below are {shell} syntax; run each environment line before its command, from the '
          f'repository root. They are for inspection: run_dataset_expansion.py runs them itself.\n')
    grand = 0
    for stage, todo in stages:
        status, per_block = {}, {}
        print(f'===== stage {stage}: {len(todo)} jobs =====')
        for p, s, r, m, seed in todo:
            js = xl.job_spec(p, s, r, m, seed)
            st = xl.manifest_status(js['tag'])
            state = xl.selection_state(js)
            if st:
                key = st
            elif state == xl.NOT_CONSTRUCTIBLE:
                key = 'not constructible on this split (skipped, as in run_critical_experiments)'
            else:
                key = state
            status[key] = status.get(key, 0) + 1
            block = (p, r, seed)
            per_block.setdefault(block, {}).setdefault(key, 0)
            per_block[block][key] += 1
            print(f"[{key}] {js['tag']}\n  {xl.format_env('PGPL_AUGSBURG_SPLIT_DIR', js['split_dir'])}\n"
                  f"  {xl.format_command(js['command'])}")
        print(f'\nStage {stage}, jobs per block (protocol, rho, model seed):')
        for (p, r, seed), counts in per_block.items():
            print(f'  {p:8s} rho {r:.2f} seed {seed}: ' + ', '.join(f'{k}: {v}' for k, v in sorted(counts.items())))
        print(f'Stage {stage} TOTAL GPU jobs: {len(todo)} ({", ".join(f"{k}: {v}" for k, v in sorted(status.items()))})\n')
        grand += len(todo)
    print(f'ALL STAGES: {grand} GPU jobs listed')
    return 0


def run_jobs(todo, max_consecutive):
    failures, consecutive = [], 0
    for p, s, r, m, seed in todo:
        try:
            outcome = xl.run_job(p, s, r, m, seed)
            if outcome == 'ran':
                consecutive = 0
        except (RuntimeError, FileNotFoundError) as exc:
            print(f'FAILED: {exc}', flush=True)
            failures.append(str(exc))
            consecutive += 1
            if consecutive >= max_consecutive:
                print(f'Stopping after {consecutive} consecutive failures; inspect study_2027/manifests and logs.',
                      flush=True)
                return failures, True
    return failures, False


def wait_only(args):
    if report_preflight(xl.preflight(require_cuda=not args.allow_cpu, require_patch=False),
                        'before waiting; an unpatched test.py is accepted here if the pending patch applies cleanly'):
        return 2
    xl.wait_for_queue()
    print('\nQueue finished (no queue process, no active manifest over 4 checks).', flush=True)
    if DEFER_FLAG.exists():
        print(f'Note: {DEFER_FLAG.relative_to(xl.ROOT)} still exists; the full run will need --ignore-defer.',
              flush=True)
    print('Next, from the repository root:\n'
          f'  git apply --check {PATCH_REL}\n'
          f'  git apply {PATCH_REL}\n'
          '  python study_2027/scripts/run_dataset_expansion.py --wait-for-queue', flush=True)
    return 0


def run_stages(args, stages):
    # Preflight BEFORE any waiting: a missing test.py patch, missing CUDA or stale thresholds fail at once.
    if report_preflight(xl.preflight(require_cuda=not args.allow_cpu), 'before any waiting'):
        return 2
    if args.wait_for_queue:
        xl.wait_for_queue()
        if report_preflight(xl.preflight(require_cuda=not args.allow_cpu), 'after the queue wait'):
            return 2
    if DEFER_FLAG.exists() and not args.ignore_defer:
        print(f'DEFERRED: {DEFER_FLAG.relative_to(xl.ROOT)} exists; no Augsburg job started. Rerun when the '
              'priority queue has removed it, or pass --ignore-defer.', flush=True)
        return 3
    failures = []
    for stage, todo in stages:
        print(f'\n===== stage {stage}: {len(todo)} jobs =====', flush=True)
        got, stopped = run_jobs(todo, args.max_consecutive_failures)
        failures += got
        if stopped:
            break
    code = subprocess.run([sys.executable, '-u', str(Path(__file__).with_name('analyze_dataset_expansion.py'))],
                          cwd=xl.ROOT).returncode
    print(f'analyze_dataset_expansion.py exit {code}')
    if failures:
        print(f'{len(failures)} job(s) failed; see study_2027/manifests and logs', flush=True)
        return 1
    return 0 if code == 0 else 1


def main():
    parser = argparse.ArgumentParser(description='Augsburg dataset expansion (selector-only and downstream).')
    parser.add_argument('--stage', choices=('selector', 'grid', 'seeds', 'downstream'), default='downstream',
                        help='downstream (default) = grid, then seeds')
    parser.add_argument('--protocols', default='pixel,released')
    parser.add_argument('--splits', default=','.join(map(str, xl.SPLITS)))
    parser.add_argument('--rho', help='selector: default 0.05,0.10; grid: default 0.10,0.05 (seeds stage: always 0.10)')
    parser.add_argument('--methods', default=','.join(xl.DOWNSTREAM_METHODS), help='grid stage methods')
    parser.add_argument('--model-seeds', default=','.join(map(str, xl.SEED_STAGE_SEEDS)),
                        help='seeds stage: replicate model seeds (default 1337,3407)')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--wait-for-queue', action='store_true')
    parser.add_argument('--wait-only', action='store_true')
    parser.add_argument('--ignore-defer', action='store_true')
    parser.add_argument('--allow-cpu', action='store_true', help='skip the CUDA preflight check')
    parser.add_argument('--max-consecutive-failures', type=int, default=3)
    args = parser.parse_args()
    protocols = parse_list(args.protocols, str)
    if any(p not in xl.PROTOCOLS for p in protocols):
        raise SystemExit(f'--protocols must be from {sorted(xl.PROTOCOLS)}')
    splits = parse_list(args.splits, int)
    methods = parse_list(args.methods, str)
    if any(m not in xl.DOWNSTREAM_METHODS for m in methods):
        raise SystemExit(f'--methods must be from {xl.DOWNSTREAM_METHODS}')
    if args.stage == 'selector':
        rhos = parse_list(args.rho, float) if args.rho else list(xl.SELECTOR_RHOS)
        stage_selector(protocols, splits, rhos)
        return 0
    if args.wait_only:
        return wait_only(args)
    rhos = parse_list(args.rho, float) if args.rho else list(xl.DOWNSTREAM_RHOS)
    model_seeds = parse_list(args.model_seeds, int)
    stages = []
    if args.stage in ('grid', 'downstream'):
        stages.append(('grid', grid_jobs(protocols, splits, rhos, methods)))
    if args.stage in ('seeds', 'downstream'):
        stages.append(('seeds', seed_jobs(protocols, splits, model_seeds)))
    if args.dry_run:
        return dry_run(stages)
    return run_stages(args, stages)


if __name__ == '__main__':
    sys.exit(main())
