"""Round-3 follow-up experiments: one command, sequential, resumable.

Steps (default order; choose a subset with --steps):
  trento_raw : Trento, label-blind raw_data candidates, rho 0.05 and 0.10,
               independent / proposed / post-admission / class-count-matched
  houston    : Houston2013 (Houston-Inductive-v1), rho 0.05 and 0.10,
               independent / proposed / post-admission
  rho_sweep  : MUUFL original splits, rho 0.15 and 0.20, proposed / post-admission
  seeds      : MUUFL original splits, rho 0.10, proposed / post-admission,
               extra model seeds 1337 and 3407 (data split and selection unchanged)
Each step runs selector-only analysis (CPU, minutes) and then downstream training
through run_critical_experiments.py, which skips VALIDATED jobs, so rerunning the
same command resumes where it stopped. A failed step is recorded and the next step
still runs. The paired analysis is regenerated at the end.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = 'study_2027/scripts'
SPLITS = '42,123,2021,3407,9999'
PRE, POST = 'pre_admission_competitive', 'post_admission_min_score'
IND, CCM = 'independent', 'class_count_matched_independent'


def selector(dataset, rho, *extra):
    return [f'{SCRIPTS}/run_selector_analysis.py', '--dataset', dataset,
            '--splits', SPLITS, '--rho', rho, *extra]


def downstream(dataset, rho, methods, *extra):
    return [f'{SCRIPTS}/run_critical_experiments.py', '--datasets', dataset,
            '--splits', SPLITS, '--rho', rho, '--methods', ','.join(methods), *extra]


STEPS = {
    'trento_raw': [
        ('Trento label-blind selector analysis',
         selector('Trento', '0.05,0.10', '--candidate-mask', 'raw_data')),
        ('Trento label-blind downstream training (40 runs)',
         downstream('Trento', '0.05,0.10', (IND, PRE, POST, CCM), '--candidate-mask', 'raw_data')),
    ],
    'houston': [
        ('Houston selector analysis',
         selector('Houston', '0.05,0.10',
                  '--table', 'study_2027/tables/extensions/original_Houston_SELECTOR_ONLY.csv')),
        ('Houston downstream training (30 runs)',
         downstream('Houston', '0.05,0.10', (IND, PRE, POST))),
    ],
    'rho_sweep': [
        ('MUUFL rho 0.15/0.20 selector analysis',
         selector('MUUFL', '0.15,0.20',
                  '--table', 'study_2027/tables/extensions/rho_sweep_MUUFL_SELECTOR_ONLY.csv')),
        ('MUUFL rho 0.15/0.20 downstream training (20 runs)',
         downstream('MUUFL', '0.15,0.20', (PRE, POST))),
    ],
    'seeds': [
        ('MUUFL rho 0.10 extra model seeds 1337/3407 (20 runs)',
         downstream('MUUFL', '0.10', (PRE, POST), '--model-seeds', '1337,3407')),
    ],
}


def stamp():
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', default=','.join(STEPS),
                        help=f'Comma-separated subset/order of: {", ".join(STEPS)}')
    args = parser.parse_args()
    steps = [s.strip() for s in args.steps.split(',') if s.strip()]
    unknown = [s for s in steps if s not in STEPS]
    if unknown:
        raise SystemExit(f'Unknown step(s): {unknown}; choose from {list(STEPS)}')
    results = []
    for step in steps:
        for title, command in STEPS[step]:
            print(f'\n{"=" * 78}\n[{stamp()}] START {step}: {title}\n{"=" * 78}', flush=True)
            code = subprocess.run([sys.executable, '-u', *command], cwd=ROOT).returncode
            print(f'[{stamp()}] END {step}: {title} -> exit {code}', flush=True)
            results.append((step, title, code))
    print(f'\n{"=" * 78}\n[{stamp()}] Regenerating paired analysis\n{"=" * 78}', flush=True)
    code = subprocess.run([sys.executable, '-u', f'{SCRIPTS}/analyze_extension_downstream.py'],
                          cwd=ROOT).returncode
    results.append(('analysis', 'analyze_extension_downstream.py', code))
    print(f'\n{"=" * 78}\nSUMMARY\n{"=" * 78}')
    for step, title, code in results:
        print(f'{"OK    " if code == 0 else "FAILED"} {step}: {title} (exit {code})')
    failed = [r for r in results if r[2] != 0]
    if failed:
        print('\nRerun the same command to resume; VALIDATED jobs are skipped. '
              'Per-job logs: study_2027/logs, manifests: study_2027/manifests')
        sys.exit(1)


if __name__ == '__main__':
    main()
