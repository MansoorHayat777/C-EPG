"""CPU selector timing with real candidate caches and labeled synthetic workloads.

Synthetic scores are inputs to selection; they are not PGPL reliability-score
computation or classification experiments. One CPU process, serial runs.
"""

from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path
from contextlib import redirect_stdout
from time import perf_counter, process_time
import tracemalloc
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from study_2027.selectors import select_pseudolabels  # noqa: E402
from config_epg import get_epg_config  # noqa: E402
from dataset_epg import load_data  # noqa: E402
from epg_module import epg_sample_selection, normalize_with_stats  # noqa: E402
from generate_seeds import load_seeds_from_json  # noqa: E402

OUT = ROOT / 'study_2027'
METHODS = ('independent', 'post_admission_min_score', 'pre_admission_competitive')


def synthetic(n, classes, overlap, seed):
    rng = np.random.default_rng(seed)
    base = rng.integers(1, classes + 1, size=n)
    extra_count = int(round(n * overlap))
    extra_ids = rng.choice(n, size=extra_count, replace=False)
    shifts = rng.integers(1, classes, size=extra_count)
    other = (base[extra_ids] - 1 + shifts) % classes + 1
    ids = np.concatenate((np.arange(n, dtype=np.int64), extra_ids))
    labels = np.concatenate((base, other))
    scores = rng.random(len(ids)).astype(np.float64)
    return ids, labels, scores


def measure(ids, classes, scores, class_count, method, label, overlap):
    args = (ids, classes, scores, np.ones(len(ids), dtype=bool),
            {c: .1 for c in range(1, class_count + 1)}, method)
    select_pseudolabels(*args)  # warm-up
    wall, cpu = [], []
    for _ in range(3):
        t0, c0 = perf_counter(), process_time()
        select_pseudolabels(*args)
        wall.append(perf_counter() - t0)
        cpu.append(process_time() - c0)
    tracemalloc.start()
    tracemalloc.reset_peak()
    select_pseudolabels(*args)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        'workload': label, 'class_count': class_count,
        'unique_candidate_samples': len(np.unique(ids)),
        'eligible_candidate_class_pairs': len(ids),
        'multi_claimed_samples': int(round(len(np.unique(ids)) * overlap)),
        'overlap_fraction': overlap, 'method': method,
        'wall_s_median': float(np.median(wall)),
        'cpu_s_median': float(np.median(cpu)),
        'peak_traced_python_bytes': peak,
        'seconds_per_pair': float(np.median(wall)) / max(1, len(ids)),
        'gpu_time_s': '', 'peak_gpu_bytes': '',
        'score_computation_s': '', 'full_generation_s': '',
        'relative_to_independent': '', 'relative_to_post_admission': '',
    }


def real_data(dataset):
    split_dir = ROOT / 'protocols' / f'{dataset}-Inductive-v1' / 'split_42'
    os.environ[f'PGPL_{dataset.upper()}_SPLIT_DIR'] = str(split_dir)
    hsi, lidar, support, test, gt = load_data(dataset)
    valid = gt != 0
    gold = np.zeros_like(valid)
    seeds = load_seeds_from_json(str(split_dir / f'seeds_{dataset.lower()}.json'))
    for coords in seeds.values():
        for row, col in coords:
            gold[row, col] = True
    stats = OUT / 'results' / 'selector_only' / dataset / 'split_42' / 'rho_0.100' / 'normalization_stats.json'
    hsi_norm, lidar_norm = normalize_with_stats(hsi, lidar, str(stats))
    cfg = get_epg_config(dataset)
    cache = np.load(OUT / 'results' / 'selector_only' / dataset / 'split_42' / 'rho_0.100' / 'candidate_scores.npz')
    ids, classes, scores = (cache[k] for k in ('candidate_ids', 'candidate_class_ids', 'reliability_scores'))
    counts = np.bincount(ids, minlength=gt.size)
    overlap = float(np.mean(counts[counts > 0] > 1))
    rows = [measure(ids, classes, scores, len(seeds), method, f'real_{dataset}_split42_rho0.10', overlap)
            for method in METHODS]
    for method, row in zip(METHODS, rows):
        times = {}
        with redirect_stdout(io.StringIO()):
            epg_sample_selection(hsi_norm, lidar_norm, gt, seeds, gold, test != 0,
                                 T_sam=cfg['T_sam'], T_h=cfg['T_h'], topk_per_class=.1,
                                 lambda_epg=cfg['lambda_epg'],
                                 selector_name=None if method == 'independent' else method,
                                 selection_mask_path=None, selection_labels_path=None,
                                 timings_out=times)
        row['score_computation_s'] = times['score_compute_s']
        row['full_generation_s'] = times['full_epg_generation_s']
    return rows


def main():
    rows = []
    for dataset in ('Trento', 'MUUFL'):
        rows.extend(real_data(dataset))
        print(f'Finished real {dataset}', flush=True)
    for c in (25, 50, 100, 250, 500, 1000):
        for overlap in (0, .05, .10, .25, .50, .75):
            ids, labels, scores = synthetic(20000, c, overlap, seed=2026)
            for method in METHODS:
                rows.append(measure(ids, labels, scores, c, method,
                                    'synthetic_scores_n20000', overlap))
        print(f'Finished synthetic classes={c}', flush=True)
    for c in (100, 1000):
        for n in (5000, 50000):
            ids, labels, scores = synthetic(n, c, .25, seed=2026)
            for method in METHODS:
                rows.append(measure(ids, labels, scores, c, method,
                                    f'synthetic_scores_n{n}', .25))
    by_case = {}
    for row in rows:
        key = (row['workload'], row['class_count'], row['overlap_fraction'])
        by_case.setdefault(key, {})[row['method']] = row['wall_s_median']
    for row in rows:
        case = by_case[(row['workload'], row['class_count'], row['overlap_fraction'])]
        row['relative_to_independent'] = row['wall_s_median'] / case['independent']
        row['relative_to_post_admission'] = row['wall_s_median'] / case['post_admission_min_score']
    path = OUT / 'tables' / 'E5_RUNTIME_MEMORY.csv'
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {len(rows)} timing rows: {path}', flush=True)


if __name__ == '__main__':
    main()
