"""Paired full-schedule E2 contrasts with the proposed selector as reference."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import statistics

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'study_2027'
SPLITS = (42, 123, 2021, 3407, 9999)
CONTROLS = ('post_admission_min_score', 'count_matched_score',
            'conflict_removal_only', 'quota_preserving_competitive')


def original_comp(dataset, split, rho):
    tag = ('competitive_epg' if dataset == 'Trento' else 'competitive_epg_topk_005') if rho == .05 else 'competitive_epg_topk_010'
    path = ROOT / 'results' / 'experiments' / f'{dataset.lower()}_inductive_v1_{tag}_split{split}' / dataset / 'summary.json'
    return json.loads(path.read_text(encoding='utf-8')), path


def control(dataset, split, rho, method):
    tag = f'{dataset.lower()}_s{split}_r{int(rho*1000):03d}_{method}'
    manifest = OUT / 'manifests' / f'{tag}.json'
    record = json.loads(manifest.read_text(encoding='utf-8'))
    if record.get('status') != 'VALIDATED':
        raise ValueError(f'Control is not validated: {manifest}')
    path = OUT / 'results' / 'experiments' / tag / dataset / 'summary.json'
    return json.loads(path.read_text(encoding='utf-8')), path


def main():
    rows = []
    print('Mean paired differences: proposed competitive minus control, percentage points')
    for dataset in ('MUUFL', 'Trento'):
        for rho in (.05, .1):
            for method in CONTROLS:
                for split in SPLITS:
                    proposed, proposed_path = original_comp(dataset, split, rho)
                    baseline, baseline_path = control(dataset, split, rho, method)
                    rows.append({
                        'dataset': dataset, 'rho': rho, 'split_seed': split,
                        'contrast': f'pre_admission_competitive_minus_{method}',
                        'proposed_OA': proposed['oa'], 'control_OA': baseline['oa'],
                        'OA_diff_pp': (proposed['oa'] - baseline['oa']) * 100,
                        'proposed_AA': proposed['aa'], 'control_AA': baseline['aa'],
                        'AA_diff_pp': (proposed['aa'] - baseline['aa']) * 100,
                        'proposed_file': proposed_path.relative_to(ROOT).as_posix(),
                        'control_file': baseline_path.relative_to(ROOT).as_posix(),
                    })
                group = [r for r in rows if r['dataset'] == dataset and r['rho'] == rho
                         and r['contrast'].endswith(method)]
                values = np.array([r['OA_diff_pp'] for r in group])
                ci = stats.t.interval(.95, len(values) - 1,
                                      loc=float(np.mean(values)),
                                      scale=float(stats.sem(values)))
                print(dataset, rho, method,
                      'mean', round(float(np.mean(values)), 2),
                      'wins', int(np.sum(values > 0)), '/5',
                      'CI', tuple(round(float(x), 2) for x in ci),
                      'splits', [round(float(x), 2) for x in values])
    path = OUT / 'tables' / 'E2_DOWNSTREAM_PAIRED.csv'
    with open(path, 'w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {len(rows)} paired rows to {path}')


if __name__ == '__main__':
    main()
