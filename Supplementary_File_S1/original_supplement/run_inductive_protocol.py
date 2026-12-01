"""Run a configuration across all splits of a versioned inductive protocol."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


PATCH_SIZES = {'Trento': 7, 'MUUFL': 9}


def main() -> None:
    parser = argparse.ArgumentParser(description='Run a versioned inductive protocol.')
    parser.add_argument('--dataset', required=True, choices=sorted(PATCH_SIZES))
    parser.add_argument('--protocol-root', required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--model-seed', type=int, default=2026)
    parser.add_argument('--extra-args', nargs=argparse.REMAINDER, default=[])
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    manifest = json.loads((Path(args.protocol_root) / 'protocol.json').read_text(encoding='utf-8'))
    if manifest.get('dataset') != args.dataset:
        raise ValueError(f"Protocol dataset is {manifest.get('dataset')}, not {args.dataset}.")
    for item in manifest['splits']:
        split_dir = Path(item['directory'])
        split_seed = item['split_seed']
        seeds = split_dir / f'seeds_{args.dataset.lower()}.json'
        experiment = f'{args.dataset.lower()}_inductive_v1_{args.name}_split{split_seed}'
        command = [
            sys.executable, 'main_epg.py', '--dataset', args.dataset, '--patch-size', str(PATCH_SIZES[args.dataset]),
            '--strict-inductive', '--seeds-path', str(seeds), '--random-seed', str(args.model_seed),
            '--experiment', experiment, '--skip-visualization', *args.extra_args,
        ]
        env = os.environ.copy()
        env[f'PGPL_{args.dataset.upper()}_SPLIT_DIR'] = str(split_dir.resolve())
        print('\n' + '=' * 80)
        print(f"Split {split_seed}: {' '.join(command)}")
        if not args.dry_run:
            subprocess.run(command, check=True, env=env)


if __name__ == '__main__':
    main()
