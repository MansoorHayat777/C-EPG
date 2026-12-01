"""Regenerate every follow-up analysis from the runs finished so far (CPU only).

Each script reads only VALIDATED runs, so this is safe while GPU jobs are running.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STEPS = (
    ('Extension suites (confirmation, label-blind, Houston, rho sweep, seeds)', 'analyze_extension_downstream.py'),
    ('Class-budget decomposition', 'analyze_class_budget_decomposition.py'),
    ('Label-blind budget controls on label-blind candidates', 'analyze_label_blind_budgets.py'),
    ('Same-pipeline original-split contrasts', 'analyze_same_pipeline.py'),
    ('Conflict-policy comparison', 'analyze_conflict_policies.py'),
    ('Selection-only vs end-to-end overhead', 'analyze_overhead.py'),
    ('Independent statistics verification', 'verify_statistics.py'),
    ('Reviewer evidence matrix (run last)', 'build_evidence_matrix.py'),
)


def main():
    failed = []
    for title, script in STEPS:
        print(f'== {title}', flush=True)
        code = subprocess.run([sys.executable, f'study_2027/scripts/{script}'], cwd=ROOT,
                              stdout=subprocess.DEVNULL).returncode
        print(f'   {"ok" if code == 0 else f"FAILED (exit {code})"}', flush=True)
        if code:
            failed.append(script)
    print('\nReports: study_2027/reports/{EXTENSION_DOWNSTREAM,CLASS_BUDGET_DECOMPOSITION,CONFLICT_POLICIES,'
          'OVERHEAD,STATISTICS_VERIFICATION}.md')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
