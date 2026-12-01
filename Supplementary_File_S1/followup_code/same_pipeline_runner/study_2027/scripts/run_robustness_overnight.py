#!/usr/bin/env python3
"""Run label-blind protocol check and confirmation split robustness.

Two overnight experiments:
1. Label-blind candidate mask (raw-data) on original splits—addresses occupancy concern
2. Confirmation splits (spatial replication)—tests robustness across spatial divisions
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def run_command(cmd: list[str], description: str) -> int:
    print(f"\n{'='*70}")
    print(f"Running: {description}")
    print(f"Command: {' '.join(cmd)}")
    print('='*70 + '\n')
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode != 0:
        print(f"\n❌ FAILED: {description} (exit code {result.returncode})")
        return result.returncode
    print(f"\n✓ Completed: {description}")
    return 0

def main():
    experiments = [
        # Experiment 1: Label-blind protocol check
        # Tests whether advantage persists when candidate pool is derived from raw data (no ground truth occupancy)
        {
            'description': 'Label-blind candidate mask (raw-data domain)',
            'cmd': [
                sys.executable, 'study_2027/scripts/run_selector_analysis.py',
                '--dataset', 'MUUFL',
                '--splits', '42,123,2021,3407,9999',
                '--rho', '0.10',
                '--candidate-mask', 'raw_data',
            ]
        },
        # Experiment 2: Confirmation splits (spatial replication)
        # Tests robustness across different spatial train/test divisions (uses mathematical constant seeds)
        {
            'description': 'Confirmation splits (spatial replication)',
            'cmd': [
                sys.executable, 'study_2027/scripts/run_selector_analysis.py',
                '--dataset', 'MUUFL',
                '--splits', '31415,27182,16180,57721,86753',
                '--rho', '0.10',
                '--protocol-family', 'confirmation',
            ]
        },
    ]

    failed = []
    for exp in experiments:
        if run_command(exp['cmd'], exp['description']) != 0:
            failed.append(exp['description'])

    print(f"\n{'='*70}")
    print("SUMMARY")
    print('='*70)
    if failed:
        print(f"❌ {len(failed)} experiment(s) failed:")
        for desc in failed:
            print(f"   - {desc}")
        return 1
    else:
        print("✓ All experiments completed successfully")
        print("\nNext steps:")
        print("  1. Review results in study_2027/tables/extensions/")
        print("  2. Run study_2027/scripts/write_e2_report.py to summarize findings")
        return 0

if __name__ == '__main__':
    sys.exit(main())
