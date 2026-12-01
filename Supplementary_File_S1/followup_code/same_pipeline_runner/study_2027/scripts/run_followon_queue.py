"""Follow-on GPU queue (user-approved 2026-11-08), strictly sequential, resumable.

1. Waits until the class-budget/round-3 queue is gone (no queue process, no active RUNNING manifest; 4 idle checks).
2. Same-pipeline re-runs on the original splits: runner pre_admission_competitive and independent,
   MUUFL and Trento, rho 0.10 and 0.05, model seed 2026 (40 runs). Plan fixed beforehand:
   study_2027/analysis_plans/SAME_PIPELINE_AMENDMENT_2026-11-08.md.
3. Refreshes every analysis (reports/SAME_PIPELINE.md among them).
4. Applies the pending test.py patch (adds the Augsburg class names; nothing else changes) unless it is
   already applied. It is applied only here, after every MUUFL/Trento job has finished.
5. Augsburg: run_dataset_expansion.py (grid of 140 jobs, then the seed stage of 120 jobs).
6. Refreshes every analysis again.
Rerun the same command to resume: VALIDATED jobs are skipped. --dry-run prints the plan only.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
S = 'study_2027/scripts/'
PATCH = 'study_2027/pending_patches/test.py.patch'
sys.path.insert(0, str(ROOT / 'study_2027' / 'scripts'))


def step(title, args, dry):
    print(f'\n{"=" * 78}\n[{datetime.now():%Y-%m-%d %H:%M:%S}] START {title}\n{"=" * 78}', flush=True)
    if dry:
        print('DRY RUN:', ' '.join(args), flush=True)
        return 0
    code = subprocess.run(args, cwd=ROOT).returncode
    print(f'[{datetime.now():%Y-%m-%d %H:%M:%S}] END {title} -> exit {code}', flush=True)
    return code


def git(*args):
    return subprocess.run(['git', '-c', 'safe.directory=*', *args], cwd=ROOT, capture_output=True, text=True)


def apply_patch(dry):
    if git('apply', '--reverse', '--check', PATCH).returncode == 0:
        print('test.py patch already applied', flush=True)
        return 0
    check = git('apply', '--check', PATCH)
    if check.returncode != 0:
        print(f'test.py patch does not apply cleanly:\n{check.stderr}', flush=True)
        return 1
    if dry:
        print(f'DRY RUN: git apply {PATCH}', flush=True)
        return 0
    done = git('apply', PATCH)
    print('test.py patch applied' if done.returncode == 0 else f'git apply failed:\n{done.stderr}', flush=True)
    return done.returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--no-wait', action='store_true', help='skip waiting for the earlier queue')
    args = parser.parse_args()
    py = sys.executable
    if not args.no_wait and not args.dry_run:
        import expansion_lib as xl
        xl.wait_for_queue()
    results = [('same-pipeline re-runs (40 runs)', step(
        'same-pipeline re-runs: proposed + independent, original splits',
        [py, '-u', S + 'run_critical_experiments.py', '--datasets', 'MUUFL,Trento', '--rho', '0.10,0.05',
         '--methods', 'pre_admission_competitive,independent', '--ignore-defer'], args.dry_run))]
    results.append(('refresh analyses', step('refresh analyses', [py, S + 'refresh_all_analyses.py'], args.dry_run)))
    print(f'\n[{datetime.now():%Y-%m-%d %H:%M:%S}] apply test.py patch for Augsburg', flush=True)
    patch_code = apply_patch(args.dry_run)
    results.append(('apply test.py patch', patch_code))
    if patch_code == 0:
        results.append(('Augsburg grid + seed stage', step(
            'Augsburg: grid (140 jobs), then seed stage (120 jobs)',
            [py, '-u', S + 'run_dataset_expansion.py'] + (['--dry-run'] if args.dry_run else []), False)))
    else:
        print('Augsburg skipped: the test.py patch is needed first.', flush=True)
    results.append(('refresh analyses', step('refresh analyses', [py, S + 'refresh_all_analyses.py'], args.dry_run)))
    print('\nSUMMARY')
    for title, code in results:
        print(f'{"OK    " if code == 0 else "FAILED"} {title} (exit {code})')
    sys.exit(1 if any(code for _, code in results) else 0)


if __name__ == '__main__':
    main()
