"""Class-budget-first GPU queue, strictly sequential (one GPU job at a time).

1. Waits until no follow-up job is active (a RUNNING manifest whose stdout log
   changed in the last 10 minutes), confirmed over 4 checks 30 s apart.
2. Runs the 60 label-blind class-budget controls on the original splits
   (MUUFL, Trento x rho 0.10, 0.05 x proportional / uniform / uncontested).
3. Builds and runs the same three controls on the label-blind raw-data
   candidate suite (MUUFL, rho 0.10; 15 runs).
4. Runs model-seed replicates (1337, 3407) of class_count_matched and the three
   budget controls on MUUFL rho 0.10 (40 runs), because training is not
   bit-wise deterministic.
5. Removes study_2027/DEFER_NEW_JOBS and resumes the deferred round-3 steps
   in the order seeds (proposed/post replicates), rho_sweep, houston.
6. Refreshes every analysis.
Rerunning this command resumes: VALIDATED jobs are skipped.
GPU choice: sequential. On 2026-11-08 a single MUUFL/Trento job already used
77-89% GPU utilization (RTX 5090), so concurrency was not expected to raise
throughput and would add timing variability.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'study_2027'
FLAG = OUT / 'DEFER_NEW_JOBS'
BUDGETS = 'budget_proportional_independent,budget_uniform_independent,budget_uncontested_independent'


def active_jobs():
    now = time.time()
    active = []
    for m in (OUT / 'manifests').glob('*.json'):
        try:
            man = json.loads(m.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if man.get('status') != 'RUNNING':
            continue
        log = ROOT / man.get('stdout_log', '')
        if log.exists() and now - log.stat().st_mtime < 600:
            active.append(m.stem)
    return active


def wait_idle():
    idle = 0
    while idle < 4:
        jobs = active_jobs()
        if jobs:
            idle = 0
            print(f'[{datetime.now():%H:%M:%S}] waiting: active job {jobs[0]}', flush=True)
            time.sleep(60)
        else:
            idle += 1
            time.sleep(30)


def step(title, args):
    print(f'\n{"=" * 78}\n[{datetime.now():%Y-%m-%d %H:%M:%S}] START {title}\n{"=" * 78}', flush=True)
    code = subprocess.run([sys.executable, '-u', *args], cwd=ROOT).returncode
    print(f'[{datetime.now():%Y-%m-%d %H:%M:%S}] END {title} -> exit {code}', flush=True)
    return code


def main():
    if not FLAG.exists():
        FLAG.write_text('Created by run_class_budget_priority_queue.py: round-3 steps wait until the class-budget '
                        'budget controls finish.\n', encoding='utf-8')
    wait_idle()
    results = []
    s = 'study_2027/scripts/'
    results.append(('budget controls, original splits (60 runs)', step(
        'budget controls, original splits', [s + 'run_critical_experiments.py', '--datasets', 'MUUFL,Trento',
                                             '--rho', '0.10,0.05', '--methods', BUDGETS, '--ignore-defer'])))
    results.append(('build raw-data budget controls (CPU)', step(
        'build raw-data budget controls', [s + 'build_budget_controls.py', '--datasets', 'MUUFL',
                                           '--rho', '0.10', '--suite', 'raw_data'])))
    results.append(('budget controls, label-blind candidates (15 runs)', step(
        'budget controls, label-blind candidates', [s + 'run_critical_experiments.py', '--datasets', 'MUUFL',
                                                    '--rho', '0.10', '--methods', BUDGETS,
                                                    '--candidate-mask', 'raw_data', '--ignore-defer'])))
    # Training is not bit-wise deterministic (identical pools and seed differed by up to 8.28 pp OA), so the
    # main class-budget cell gets model-seed replicates for every budget-type control; round-3 "seeds" adds the
    # proposed and post-admission replicates. Uniform replication, no run selection.
    results.append(('class-budget seed replicates, MUUFL rho 0.10 (40 runs)', step(
        'class-budget seed replicates', [s + 'run_critical_experiments.py', '--datasets', 'MUUFL', '--rho', '0.10',
                                 '--methods', 'class_count_matched_independent,' + BUDGETS,
                                 '--model-seeds', '1337,3407', '--ignore-defer'])))
    FLAG.unlink(missing_ok=True)
    results.append(('round-3 remaining steps', step(
        'round-3 remaining steps', [s + 'run_round3_experiments.py', '--steps', 'seeds,rho_sweep,houston'])))
    results.append(('refresh analyses', step('refresh analyses', [s + 'refresh_all_analyses.py'])))
    print('\nSUMMARY')
    for title, code in results:
        print(f'{"OK    " if code == 0 else "FAILED"} {title} (exit {code})')
    sys.exit(1 if any(code for _, code in results) else 0)


if __name__ == '__main__':
    main()
