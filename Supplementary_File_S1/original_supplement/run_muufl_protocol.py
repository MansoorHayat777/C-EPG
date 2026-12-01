"""Run one PGPL configuration across every MUUFL-Inductive-v1 split."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run a configuration on MUUFL-Inductive-v1.')
    parser.add_argument('--protocol-root', default='protocols/MUUFL-Inductive-v1')
    parser.add_argument('--name', default='pgpl_baseline', help='Short configuration name for output isolation.')
    parser.add_argument('--model-seed', type=int, default=2026,
                        help='Fixed model/training seed shared across protocol splits.')
    parser.add_argument('--extra-args', nargs=argparse.REMAINDER, default=[],
                        help='Extra main_epg.py arguments, placed after --extra-args.')
    parser.add_argument('--dry-run', action='store_true')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.protocol_root)
    manifest_path = root / 'protocol.json'
    if not manifest_path.is_file():
        raise FileNotFoundError(f'Protocol manifest not found: {manifest_path}. Run create_muufl_protocol.py first.')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    for item in manifest['splits']:
        split_dir = Path(item['directory'])
        split_seed = item['split_seed']
        seeds_path = split_dir / 'seeds_muufl.json'
        experiment = f'muufl_inductive_v1_{args.name}_split{split_seed}'
        command = [
            sys.executable, 'main_epg.py', '--dataset', 'MUUFL', '--patch-size', '9',
            '--strict-inductive', '--seeds-path', str(seeds_path),
            '--random-seed', str(args.model_seed), '--experiment', experiment,
            '--skip-visualization', *args.extra_args,
        ]
        env = os.environ.copy()
        env['PGPL_MUUFL_SPLIT_DIR'] = str(split_dir.resolve())
        print('\n' + '=' * 80)
        print(f"Split {split_seed}: {' '.join(command)}")
        if args.dry_run:
            continue
        subprocess.run(command, check=True, env=env)


if __name__ == '__main__':
    main()
