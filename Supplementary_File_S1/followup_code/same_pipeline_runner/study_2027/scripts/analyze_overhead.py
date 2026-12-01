"""Separate selection-only overhead from end-to-end training time (bqdW).

A. Selection only (CPU): tables/E5_RUNTIME_MEMORY.csv, produced by
   scripts/run_scalability.py (median of 3 timed repeats of select_pseudolabels
   on cached candidate costs; peak traced Python memory via tracemalloc; for the
   real workloads also the candidate-score computation and the full EPG
   candidate-generation time).
B. End to end (GPU): every VALIDATED follow-up-runner job; wall-clock is
   finished_utc - started_utc of the whole main_epg job (selection from cached
   costs, three-stage training, evaluation). Jobs whose wall-clock interval
   overlaps another job are excluded (concurrent GPU use distorts timing).
   Pool size is the trained pseudo-label pool.
Output: study_2027/reports/OVERHEAD.md
"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'study_2027'
TAG = re.compile(r'^(muufl|trento|houston)_s(\d+)_r(\d{3})_(.+?)(_conf|_raw)?(_m\d+)?$')


def selection_only(lines):
    rows = list(csv.DictReader(open(OUT / 'tables' / 'E5_RUNTIME_MEMORY.csv', encoding='utf-8')))
    lines += ['## A. Selection only (CPU, cached candidate costs)\n',
              'Source: `tables/E5_RUNTIME_MEMORY.csv` from `scripts/run_scalability.py` (median of 3 repeats; '
              'peak traced Python memory). Real workloads: split 42, rho = 0.10.\n',
              '| workload | method | candidate pairs | selection wall (ms) | peak Python memory (MB) | '
              'x independent | x post-admission | candidate-score computation (s) | full EPG candidate generation (s) |',
              '|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        if not r['workload'].startswith('real_'):
            continue
        lines.append(f"| {r['workload']} | {r['method']} | {r['eligible_candidate_class_pairs']} | "
                     f"{1000 * float(r['wall_s_median']):.1f} | {int(r['peak_traced_python_bytes']) / 1e6:.1f} | "
                     f"{float(r['relative_to_independent']):.2f} | {float(r['relative_to_post_admission']):.2f} | "
                     f"{float(r['score_computation_s']):.3f} | {float(r['full_generation_s']):.3f} |")
    synth = defaultdict(dict)
    for r in rows:
        if r['workload'].startswith('synthetic'):
            synth[(r['workload'], r['class_count'], r['overlap_fraction'])][r['method']] = float(r['wall_s_median'])
    ratios = [v['pre_admission_competitive'] / v['independent'] for v in synth.values()
              if 'pre_admission_competitive' in v and v.get('independent')]
    worst = max(synth.items(), key=lambda kv: kv[1].get('pre_admission_competitive', 0))
    lines += ['',
              f'Synthetic scaling ({len(synth)} workloads: 25-1000 classes, overlap 0-0.75, 5k-50k samples): '
              f'competitive / independent selection-time ratio median {np.median(ratios):.2f}, range '
              f'{min(ratios):.2f}-{max(ratios):.2f}; slowest competitive selection {1000 * worst[1]["pre_admission_competitive"]:.0f} ms '
              f'({worst[0][0]}, {worst[0][1]} classes, overlap {float(worst[0][2]):.2f}).',
              'Selection is a CPU step on cached costs and needs no network forward pass; it runs once before training.\n']


def end_to_end(lines):
    jobs = []
    for m in (OUT / 'manifests').glob('*.json'):
        man = json.loads(m.read_text(encoding='utf-8'))
        if not man.get('finished_utc'):
            continue
        start = datetime.fromisoformat(man['started_utc'])
        end = datetime.fromisoformat(man['finished_utc'])
        jobs.append({'tag': m.stem, 'start': start, 'end': end, 'status': man.get('status'),
                     'gpu': man.get('gpu', ''), 'out': ROOT / man['output_dir']})
    for j in jobs:
        j['concurrent'] = any(o is not j and o['start'] < j['end'] and j['start'] < o['end'] for o in jobs)
    external = external_windows()
    groups = defaultdict(list)
    excluded = excluded_external = 0
    for j in jobs:
        mt = TAG.match(j['tag'])
        if not mt or j['status'] != 'VALIDATED':
            continue
        if j['concurrent']:
            excluded += 1
            continue
        if any(s < j['end'] and j['start'] < e for s, e in external):
            excluded_external += 1
            continue
        ds, split, rho, method, suite, seed = mt.groups()
        mask = j['out'] / 'epg_selection_mask.npy'
        pool = int(np.load(mask).sum()) if mask.exists() else None
        key = (ds, rho, (suite or '') + (seed or ''))
        groups[key].append((method, (j['end'] - j['start']).total_seconds() / 60, pool, j['gpu']))
    lines += ['## B. End to end (one GPU job per run)\n',
              'Wall-clock of the whole `main_epg` job (selection from cached costs, three-stage training, evaluation) '
              f'from run manifests; VALIDATED, non-overlapping jobs only ({excluded} jobs overlapping another follow-up '
              f'job excluded; {excluded_external} jobs overlapping recorded GPU load from other projects excluded, see '
              '`audit/EXTERNAL_GPU_LOAD.json`). '
              'Differences between methods here reflect the size of the trained pseudo-label pool, not selection cost '
              '(section A: milliseconds).\n',
              '| dataset | rho | suite | method | jobs | mean minutes | min-max | mean pool size |',
              '|---|---|---|---|---|---|---|---|']
    for (ds, rho, suite), items in sorted(groups.items()):
        by = defaultdict(list)
        for method, minutes, pool, gpu in items:
            by[method].append((minutes, pool))
        for method, v in sorted(by.items()):
            mins = [x[0] for x in v]
            pools = [x[1] for x in v if x[1] is not None]
            pool = f'{np.mean(pools):.0f}' if pools else 'n/a'
            lines.append(f"| {ds} | {int(rho) / 1000:.2f} | {suite or 'original'} | {method} | {len(v)} | "
                         f"{np.mean(mins):.2f} | {min(mins):.2f}-{max(mins):.2f} | {pool} |")
    gpus = sorted({j['gpu'] for j in jobs if j['gpu']})
    lines += ['', f'GPU(s) recorded in manifests: {", ".join(gpus) or "not recorded"}.',
              'Limitations: one job per split and method; wall-clock includes data loading and evaluation; the included '
              'jobs did not overlap any other follow-up job or any recorded GPU job from another project, but load before '
              'the first recorded window was not monitored, so small differences (under about 0.5 min) are within '
              'timing noise. Overlapping jobs are excluded rather than corrected.']


def external_windows():
    """GPU-load windows from other projects; an open window (end_local null) extends indefinitely."""
    path = OUT / 'audit' / 'EXTERNAL_GPU_LOAD.json'
    if not path.exists():
        return []
    far = datetime.fromisoformat('9999-01-01T00:00:00+00:00')
    return [(datetime.fromisoformat(w['start_local']),
             datetime.fromisoformat(w['end_local']) if w.get('end_local') else far)
            for w in json.loads(path.read_text(encoding='utf-8'))['windows']]


def main():
    lines = ['# Computational overhead: selection only vs end to end\n',
             'Generated by `study_2027/scripts/analyze_overhead.py`.\n']
    selection_only(lines)
    end_to_end(lines)
    report = OUT / 'reports' / 'OVERHEAD.md'
    report.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
