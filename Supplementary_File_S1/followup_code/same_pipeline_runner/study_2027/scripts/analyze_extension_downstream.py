"""Paired downstream analysis for the follow-up extension suites.

Reads only runs whose manifest status is VALIDATED, so it can be rerun while
jobs are still in progress; suites with no finished runs are reported as such.
Differences are proposed (pre_admission_competitive) minus each baseline,
paired by split. Outputs:
  study_2027/tables/extensions/EXTENSION_DOWNSTREAM_RUNS.csv
  study_2027/tables/extensions/EXTENSION_DOWNSTREAM_PAIRED.csv
  study_2027/reports/EXTENSION_DOWNSTREAM.md
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'study_2027'
PRE, POST = 'pre_admission_competitive', 'post_admission_min_score'
IND, CCM = 'independent', 'class_count_matched_independent'
ORIG = (42, 123, 2021, 3407, 9999)
CONF = (31415, 27182, 16180, 57721, 86753)
METRICS = ('oa', 'aa', 'kappa')
# key, title, dataset, rho tag, splits, tag suffix, methods (proposed first), selector table
SUITES = (
    ('muufl_conf', 'MUUFL confirmation splits, rho 0.10', 'MUUFL', '100', CONF, '_conf',
     (PRE, POST, IND, CCM), 'extensions/confirmation_MUUFL_SELECTOR_ONLY.csv'),
    ('muufl_raw', 'MUUFL label-blind candidates, rho 0.10', 'MUUFL', '100', ORIG, '_raw',
     (PRE, POST, IND, CCM), 'extensions/raw_data_MUUFL_SELECTOR_ONLY.csv'),
    ('trento_raw_005', 'Trento label-blind candidates, rho 0.05', 'Trento', '050', ORIG, '_raw',
     (PRE, POST, IND, CCM), 'extensions/raw_data_Trento_SELECTOR_ONLY.csv'),
    ('trento_raw_010', 'Trento label-blind candidates, rho 0.10', 'Trento', '100', ORIG, '_raw',
     (PRE, POST, IND, CCM), 'extensions/raw_data_Trento_SELECTOR_ONLY.csv'),
    ('houston_005', 'Houston2013, rho 0.05', 'Houston', '050', ORIG, '',
     (PRE, POST, IND), 'extensions/original_Houston_SELECTOR_ONLY.csv'),
    ('houston_010', 'Houston2013, rho 0.10', 'Houston', '100', ORIG, '',
     (PRE, POST, IND), 'extensions/original_Houston_SELECTOR_ONLY.csv'),
    ('muufl_r150', 'MUUFL original splits, rho 0.15', 'MUUFL', '150', ORIG, '',
     (PRE, POST), 'extensions/rho_sweep_MUUFL_SELECTOR_ONLY.csv'),
    ('muufl_r200', 'MUUFL original splits, rho 0.20', 'MUUFL', '200', ORIG, '',
     (PRE, POST), 'extensions/rho_sweep_MUUFL_SELECTOR_ONLY.csv'),
    ('muufl_m1337', 'MUUFL original splits, rho 0.10, model seed 1337', 'MUUFL', '100', ORIG,
     '_m1337', (PRE, POST), None),
    ('muufl_m3407', 'MUUFL original splits, rho 0.10, model seed 3407', 'MUUFL', '100', ORIG,
     '_m3407', (PRE, POST), None),
)


def load_run(dataset, rho_tag, split, method, suffix):
    tag = f'{dataset.lower()}_s{split}_r{rho_tag}_{method}{suffix}'
    manifest_path = OUT / 'manifests' / f'{tag}.json'
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('status') != 'VALIDATED':
        return None
    summary = json.loads((OUT / 'results' / 'experiments' / tag / dataset /
                          'summary.json').read_text(encoding='utf-8'))
    minutes = (datetime.fromisoformat(manifest['finished_utc']) -
               datetime.fromisoformat(manifest['started_utc'])).total_seconds() / 60
    return {'tag': tag, 'minutes': minutes, **{m: float(summary[m]) for m in METRICS}}


def paired(diffs):
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    out = {'n': n, 'mean': float(d.mean()), 'wins': int((d > 0).sum()),
           'ci_low': float('nan'), 'ci_high': float('nan'), 'wilcoxon_p': float('nan')}
    if n >= 2:
        half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
        out['ci_low'], out['ci_high'] = float(d.mean() - half), float(d.mean() + half)
        if np.any(d != 0):
            out['wilcoxon_p'] = float(stats.wilcoxon(d, alternative='two-sided',
                                                     method='exact').pvalue)
    return out


def fmt(x, signed=True):
    if x is None or np.isnan(x):
        return 'n/a'
    return f'{x:+.2f}' if signed else f'{x:.3f}'


def paired_line(label, metric, pairs):
    res = paired([d for _, d in pairs])
    per_split = ', '.join(f'{s}: {d:+.2f}' for s, d in pairs)
    return res, (f"| {label} | {metric} | {res['n']} | {fmt(res['mean'])} | {res['wins']}/{res['n']} | "
                 f"[{fmt(res['ci_low'])}, {fmt(res['ci_high'])}] | {fmt(res['wilcoxon_p'], False)} | "
                 f'{per_split} |')


def selector_summary(table, dataset, rho, methods, label_blind):
    path = OUT / 'tables' / table
    if not path.exists():
        return []
    rows = [r for r in csv.DictReader(open(path, encoding='utf-8'))
            if r['dataset'] == dataset and abs(float(r['rho']) - rho) < 1e-9]
    if not rows:
        return []
    lines = ['\nSelector-only pool statistics (means over splits):\n',
             '| method | pool size | contested candidates | contested among admitted |'
             + ('' if label_blind else ' pool purity (%) |'),
             '|---|---|---|---|' + ('' if label_blind else '---|')]
    for m in methods:
        sub = [r for r in rows if r['method'] == m]
        if not sub:
            continue
        cells = [f"{np.mean([int(r['unique_selected']) for r in sub]):.0f}",
                 f"{np.mean([int(r['multi_claimed_eligible']) for r in sub]):.0f}",
                 f"{np.mean([int(r['multi_admitted_before_dedup']) for r in sub]):.0f}"]
        if not label_blind:
            cells.append(f"{100 * np.mean([float(r['pool_purity']) for r in sub]):.1f}")
        lines.append(f'| {m} | ' + ' | '.join(cells) + ' |')
    if label_blind:
        lines.append('\nPool purity is omitted for label-blind candidates: unlabeled pixels '
                     'have no ground truth, so purity is not defined for them.')
    return lines


def seed_section():
    """Combine model seeds 2026 (E2 table), 1337 and 3407 for MUUFL rho 0.10."""
    base = {}
    path = OUT / 'tables' / 'E2_DOWNSTREAM_PAIRED.csv'
    for r in csv.DictReader(open(path, encoding='utf-8')):
        if (r['dataset'] == 'MUUFL' and abs(float(r['rho']) - 0.10) < 1e-9 and
                r['contrast'] == f'{PRE}_minus_{POST}'):
            base[int(r['split_seed'])] = float(r['OA_diff_pp'])
    per_seed = {2026: base}
    for seed in (1337, 3407):
        diffs = {}
        for s in ORIG:
            a, b = load_run('MUUFL', '100', s, PRE, f'_m{seed}'), load_run('MUUFL', '100', s, POST, f'_m{seed}')
            if a and b:
                diffs[s] = 100 * (a['oa'] - b['oa'])
        per_seed[seed] = diffs
    if not (per_seed[1337] or per_seed[3407]):
        return ['\n## MUUFL rho 0.10 across model seeds\n', 'No extra-seed runs finished yet.']
    lines = ['\n## MUUFL rho 0.10 across model seeds (proposed minus post-admission, OA pp)\n',
             'Seed 2026 values are the submitted runs (E2_DOWNSTREAM_PAIRED.csv); seeds 1337 '
             'and 3407 change only model/training randomness.\n',
             '| split | seed 2026 | seed 1337 | seed 3407 | mean over available seeds |',
             '|---|---|---|---|---|']
    split_means, all_pairs = [], []
    for s in ORIG:
        vals = [per_seed[k].get(s) for k in (2026, 1337, 3407)]
        got = [v for v in vals if v is not None]
        all_pairs += [(f'{s}/{k}', per_seed[k][s]) for k in (2026, 1337, 3407) if s in per_seed[k]]
        if got:
            split_means.append((s, float(np.mean(got))))
        lines.append(f'| {s} | ' + ' | '.join('n/a' if v is None else f'{v:+.2f}' for v in vals)
                     + f" | {fmt(np.mean(got)) if got else 'n/a'} |")
    lines += ['\n| summary | metric | n | mean (pp) | wins | 95% CI | Wilcoxon p | values |',
              '|---|---|---|---|---|---|---|---|']
    lines.append(paired_line('seed-averaged, per split', 'OA', split_means)[1])
    lines.append(paired_line('all split x seed pairs', 'OA', all_pairs)[1]
                 + '\n\nThe split x seed pairs are not independent (5 splits); the seed-averaged '
                   'row is the inferential summary.')
    return lines


def main():
    run_rows, paired_rows = [], []
    lines = ['# Extension downstream results\n',
             'Generated by `study_2027/scripts/analyze_extension_downstream.py` from VALIDATED '
             'manifests only. OA/AA in percent; differences are proposed '
             '(pre_admission_competitive) minus baseline, in percentage points, paired by split. '
             'CI is a two-sided 95% t interval; Wilcoxon is exact two-sided (minimum attainable '
             'p with n = 5 is 0.0625).\n']
    for key, title, dataset, rho_tag, splits, suffix, methods, table in SUITES:
        runs = {(s, m): load_run(dataset, rho_tag, s, m, suffix) for s in splits for m in methods}
        done = sum(r is not None for r in runs.values())
        lines.append(f'\n## {title}\n')
        if done == 0:
            lines.append('No validated runs yet.')
            continue
        lines.append(f'Validated runs: {done} of {len(splits) * len(methods)} '
                     '(a control that cannot be constructed on a split is shown as n/a).\n')
        lines.append('| split | ' + ' | '.join(methods) + ' |')
        lines.append('|---|' + '---|' * len(methods))
        for s in splits:
            cells = []
            for m in methods:
                r = runs[(s, m)]
                cells.append('n/a' if r is None else f"{100 * r['oa']:.2f}")
                if r is not None:
                    run_rows.append({'suite': key, 'dataset': dataset, 'rho_tag': rho_tag,
                                     'split': s, 'method': m, 'tag': r['tag'],
                                     **{k: round(100 * r[k], 4) for k in METRICS},
                                     'wall_minutes': round(r['minutes'], 2)})
            lines.append(f'| {s} | ' + ' | '.join(cells) + ' |')
        lines.append('\n| proposed minus | metric | n | mean (pp) | wins | 95% CI | Wilcoxon p | per split |')
        lines.append('|---|---|---|---|---|---|---|---|')
        for base in methods[1:]:
            for metric in ('oa', 'aa'):
                pairs = [(s, 100 * (runs[(s, PRE)][metric] - runs[(s, base)][metric]))
                         for s in splits if runs[(s, PRE)] and runs[(s, base)]]
                if not pairs:
                    continue
                res, line = paired_line(base, metric.upper(), pairs)
                lines.append(line)
                paired_rows.append({'suite': key, 'baseline': base, 'metric': metric, **res,
                                    'per_split': ', '.join(f'{s}: {d:+.2f}' for s, d in pairs)})
        lines.append('\n| method | runs | mean wall-clock per job (min) |')
        lines.append('|---|---|---|')
        for m in methods:
            mins = [runs[(s, m)]['minutes'] for s in splits if runs[(s, m)]]
            lines.append(f'| {m} | {len(mins)} | ' + (f'{np.mean(mins):.2f}' if mins else 'n/a') + ' |')
        if table:
            lines += selector_summary(table, dataset, int(rho_tag) / 1000, methods, suffix == '_raw')
    lines += seed_section()
    lines.append('\nWall-clock is the full training job (selection from cached candidate scores, '
                 '3-stage training, evaluation) on one GPU, run sequentially.')
    tables = OUT / 'tables' / 'extensions'
    tables.mkdir(parents=True, exist_ok=True)
    for name, rows in (('EXTENSION_DOWNSTREAM_RUNS.csv', run_rows),
                       ('EXTENSION_DOWNSTREAM_PAIRED.csv', paired_rows)):
        if rows:
            with open(tables / name, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    report = OUT / 'reports' / 'EXTENSION_DOWNSTREAM.md'
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    print(f'\nWrote {report.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
