"""Confirm C-EPG robustness over additional model/training random seeds.

The confirmation data splits and seed coordinates remain fixed.  This runner
changes only model/training randomness and executes original PGPL and the
locked competitive-EPG method as matched pairs.
"""

from __future__ import annotations

import argparse
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description='Run matched C-EPG confirmation stability experiments.')
    parser.add_argument('--protocol-root', default='protocols/MUUFL-Inductive-v1-confirmation')
    parser.add_argument('--model-seeds', default='1337,3407',
                        help='Additional comma-separated model seeds. Seed 2026 already completed.')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    model_seeds = [int(value.strip()) for value in args.model_seeds.split(',') if value.strip()]
    if not model_seeds:
        raise ValueError('Provide at least one model seed.')

    variants = {
        'pgpl': [],
        'competitive_epg': ['--epg-topk', '0.05', '--epg-competitive'],
    }
    for model_seed in model_seeds:
        for variant, extra_args in variants.items():
            name = f'confirmation_{variant}_seed{model_seed}'
            command = [
                sys.executable, 'run_muufl_protocol.py', '--protocol-root', args.protocol_root,
                '--name', name, '--model-seed', str(model_seed),
            ]
            if args.dry_run:
                command.append('--dry-run')
            command.extend(['--extra-args', *extra_args])
            print('\n' + '=' * 80)
            print(' '.join(command))
            if not args.dry_run:
                subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
