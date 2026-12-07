"""Class-budget decomposition of the competitive-assignment effect.

Original 5 splits per cell (MUUFL / Trento x rho 0.05 / 0.10). Sources:
  paper pipeline runs  results/experiments/<family>_split<s>/<DS>/summary.json
    independent  : *_pgpl_baseline (rho 0.10), *_epg_topk_005 (rho 0.05)
    proposed     : taken from the proposed_file column of E2_DOWNSTREAM_PAIRED.csv
  follow-up runner runs study_2027/results/experiments/<tag>/<DS>/summary.json
    (only manifests with status VALIDATED)
Pool statistics come from the selector-only tables. Missing runs are n/a, so
the script can be rerun while jobs are in progress.

Pre-stated reading rules (fixed before the budget-control runs finished):
  * "Ownership adds a benefit beyond class budgets" requires proposed and
    class_count_matched to exceed EVERY size-matched label-blind budget control
    (proportional, uniform, uncontested) with 95% t-intervals above zero in the
    same cell. Otherwise the report states that matched class-budget controls do
    not establish an independent benefit of competitive ownership.
  * With n = 5 splits the smallest exact two-sided Wilcoxon p is 0.0625.
Output: study_2027/reports/CLASS_BUDGET_DECOMPOSITION.md (+ CSV of all paired contrasts)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'study_2027'
SPLITS = (42, 123, 2021, 3407, 9999)
CELLS = (('MUUFL', 0.10), ('MUUFL', 0.05), ('Trento', 0.10), ('Trento', 0.05))
INDEPENDENT_FAMILY = {('MUUFL', 0.10): 'muufl_inductive_v1_pgpl_baseline',
                      ('MUUFL', 0.05): 'muufl_inductive_v1_epg_topk_005',
                      ('Trento', 0.10): 'trento_inductive_v1_pgpl_baseline',
                      ('Trento', 0.05): 'trento_inductive_v1_epg_topk_005'}
RUNNER = ('post_admission_min_score', 'count_matched_score', 'conflict_removal_only',
          'quota_preserving_competitive', 'fixed_ids_independent_labels',
          'class_count_matched_independent', 'budget_proportional_independent',
          'budget_uniform_independent', 'budget_uncontested_independent')
ORDER = ('independent',) + RUNNER + ('pre_admission_competitive',)
BUDGETS = ('budget_proportional_independent', 'budget_uniform_independent',
           'budget_uncontested_independent')
# A tuple, not a generator: it is reused for every cell (a generator was exhausted after the
# first cell, which silently dropped these contrasts for the other three cells; fixed 2026-11-08).
CONTRASTS = tuple(('pre_admission_competitive', m) for m in ORDER[:-1])
DECOMPOSITION = (
    ('budget_proportional_independent', 'post_admission_min_score',
     'size only: same base pool and class mix, shrunk to the proposed total'),
    ('class_count_matched_independent', 'budget_proportional_independent',
     'class mix at fixed size: ownership-derived counts vs original mix'),
    ('budget_uncontested_independent', 'budget_proportional_independent',
     'simple conflict-aware budget vs original mix at fixed size'),
    ('budget_uniform_independent', 'budget_proportional_independent',
     'uniform budget vs original mix at fixed size'),
    ('class_count_matched_independent', 'budget_uncontested_independent',
     'ownership-derived counts vs simple conflict-aware counts'),
    ('class_count_matched_independent', 'budget_uniform_independent',
     'ownership-derived counts vs uniform counts'),
    ('pre_admission_competitive', 'class_count_matched_independent',
     'which pixels, given the class counts'),
)


CLASS_NAMES = {
    'MUUFL': ['Trees', 'Mostly grass', 'Mixed ground surface', 'Dirt and sand', 'Road', 'Water',
              'Building shadow', 'Building', 'Sidewalk', 'Yellow curb', 'Cloth panels'],
    'Trento': ['Apple trees', 'Buildings', 'Ground', 'Wood', 'Vineyard', 'Roads'],
}
_GT, _TEST = {}, {}


def per_class(summary_path, dataset, split):
    """Per-class test accuracy (%) from the run's prediction map and the split's test mask,
    plus OA recomputed from the map (validity check against summary.json)."""
    import scipy.io as sio
    pred_path = Path(summary_path).parent / 'full_inference_map.npy'
    if not pred_path.exists():
        return None
    if dataset not in _GT:
        gt = np.asarray(sio.loadmat(ROOT / 'data' / dataset / 'gt.mat')['gt'], dtype=int)
        gt[gt < 0] = 0
        _GT[dataset] = gt
    key = (dataset, split)
    if key not in _TEST:
        _TEST[key] = sio.loadmat(ROOT / 'protocols' / f'{dataset}-Inductive-v1' / f'split_{split}' /
                                 'test_mask.mat')['test_mask'].astype(int)
    pred, test = np.load(pred_path).astype(int), _TEST[key]
    labeled = test > 0
    acc = {c: 100 * float(np.mean(pred[test == c] == c)) for c in range(1, len(CLASS_NAMES[dataset]) + 1)
           if np.any(test == c)}
    return acc, 100 * float(np.mean(pred[labeled] == test[labeled]))


def summary(path):
    if not path.exists():
        return None
    s = json.loads(path.read_text(encoding='utf-8'))
    return {'oa': 100 * float(s['oa']), 'aa': 100 * float(s['aa']), 'path': path}


def runner_result(dataset, rho, split, method, suffix=''):
    tag = f'{dataset.lower()}_s{split}_r{int(round(rho * 1000)):03d}_{method}{suffix}'
    manifest = OUT / 'manifests' / f'{tag}.json'
    if not manifest.exists() or json.loads(manifest.read_text(encoding='utf-8')).get('status') != 'VALIDATED':
        return None
    return summary(OUT / 'results' / 'experiments' / tag / dataset / 'summary.json')


def proposed_paths():
    paths = {}
    with open(OUT / 'tables' / 'E2_DOWNSTREAM_PAIRED.csv', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            paths[(r['dataset'], round(float(r['rho']), 2), int(r['split_seed']))] = ROOT / r['proposed_file']
    return paths


def pool_stats():
    pools = {}
    for ds in ('MUUFL', 'Trento'):
        with open(OUT / 'tables' / f'{ds}_SELECTOR_ONLY.csv', encoding='utf-8') as f:
            for r in csv.DictReader(f):
                if r['method'] == 'random_removal':
                    continue
                pools.setdefault((ds, round(float(r['rho']), 2), r['method']), []).append(
                    (int(r['unique_selected']), float(r['pool_purity'])))
    path = OUT / 'tables' / 'extensions' / 'BUDGET_CONTROLS_SELECTOR_ONLY_original.csv'
    if path.exists():
        with open(path, encoding='utf-8') as f:
            for r in csv.DictReader(f):
                pools.setdefault((r['dataset'], round(float(r['rho']), 2), r['control']), []).append(
                    (int(r['selected']), float(r['pool_purity'])))
    return pools


def paired(d):
    d = np.asarray(d, dtype=float)
    n = len(d)
    if n < 2:
        return n, float(d.mean()) if n else float('nan'), int((d > 0).sum()), float('nan'), float('nan'), float('nan')
    half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    p = float(stats.wilcoxon(d, method='exact').pvalue) if np.any(d != 0) else float('nan')
    return n, float(d.mean()), int((d > 0).sum()), float(d.mean() - half), float(d.mean() + half), p


def fmt(x, signed=True):
    return 'n/a' if x is None or np.isnan(x) else (f'{x:+.2f}' if signed else f'{x:.3f}')


SEED_METHODS = ('post_admission_min_score', 'class_count_matched_independent') + BUDGETS + (
    'pre_admission_competitive',)


def seed_averaged(prop):
    """MUUFL rho 0.10 with model seeds 2026, 1337, 3407 averaged within each split."""
    ds, rho = 'MUUFL', 0.10
    out = ['\n## MUUFL, rho = 0.10, averaged over model seeds 2026 / 1337 / 3407\n',
           '**Analysis-plan amendment (2026-11-08, recorded before any budget-control result existed).** The audit '
           'found that runs with byte-identical training pools and the same seed differ by up to 8.28 pp OA '
           '(non-deterministic GPU training). For the main cell, every method is therefore replicated with model '
           'seeds 1337 and 3407; OA is averaged over the available seeds within each split, and paired contrasts '
           'are taken over the five split means. The reading rule is evaluated on these seed-averaged values for '
           'this cell; the single-seed sections above are kept unchanged. Seed 2026 of the proposed method is the '
           'paper-pipeline run (its pool equals the cached proposed pool).\n']
    vals = {}
    for m in SEED_METHODS:
        for s in SPLITS:
            got = []
            for seed in (2026, 1337, 3407):
                if seed == 2026:
                    r = summary(prop.get((ds, rho, s), Path('missing'))) if m == 'pre_admission_competitive' \
                        else runner_result(ds, rho, s, m)
                else:
                    r = runner_result(ds, rho, s, m, f'_m{seed}')
                if r:
                    got.append(r['oa'])
            vals[(m, s)] = got
    out.append('| method | runs (seeds x splits) | mean OA over split means | mean within-split seed SD (pp) |')
    out.append('|---|---|---|---|')
    for m in SEED_METHODS:
        means = [np.mean(vals[(m, s)]) for s in SPLITS if vals[(m, s)]]
        sds = [np.std(vals[(m, s)], ddof=1) for s in SPLITS if len(vals[(m, s)]) > 1]
        out.append(f"| {m} | {sum(len(vals[(m, s)]) for s in SPLITS)} | "
                   + (f'{np.mean(means):.2f}' if means else 'n/a') + ' | '
                   + (f'{np.mean(sds):.2f}' if sds else 'n/a') + ' |')
    out.append('\n| contrast | n splits | min seeds per split | mean | wins | 95% CI | Wilcoxon p | per split |')
    out.append('|---|---|---|---|---|---|---|---|')
    verdict = []
    pairs = [('pre_admission_competitive', b) for b in SEED_METHODS[:-1]] + [
        ('class_count_matched_independent', b) for b in BUDGETS]
    for a, b in pairs:
        d = [(s, np.mean(vals[(a, s)]) - np.mean(vals[(b, s)])) for s in SPLITS if vals[(a, s)] and vals[(b, s)]]
        if not d:
            out.append(f'| {a} minus {b} | 0 | | n/a | | | | |')
            if b in BUDGETS:
                verdict.append(None)
            continue
        seeds_min = min(min(len(vals[(a, s)]), len(vals[(b, s)])) for s, _ in d)
        n, mean, wins, lo, hi, p = paired([x for _, x in d])
        out.append(f'| {a} minus {b} | {n} | {seeds_min} | {fmt(mean)} | {wins}/{n} | [{fmt(lo)}, {fmt(hi)}] | '
                   f'{fmt(p, False)} | ' + ', '.join(f'{s}: {x:+.2f}' for s, x in d) + ' |')
        if b in BUDGETS:
            verdict.append(lo > 0 if (n == len(SPLITS) and seeds_min == 3) else None)
    if None in verdict:
        out.append('\n**Reading rule (seed-averaged):** not evaluable yet: needs all 5 splits x 3 seeds for the proposed '
                   'method, class_count_matched and every budget control.')
    elif all(verdict):
        out.append('\n**Reading rule (seed-averaged):** satisfied: the proposed method and class_count_matched both '
                   'exceed every size-matched label-blind budget control with 95% intervals above zero.')
    else:
        out.append('\n**Reading rule (seed-averaged):** NOT satisfied: matched label-blind class-budget controls do not '
                   'establish an independent benefit of competitive ownership in this cell.')
    return out


def main():
    prop = proposed_paths()
    pools = pool_stats()
    lines = ['# Class-budget decomposition\n',
             'Generated by `study_2027/scripts/analyze_class_budget_decomposition.py`. Original splits '
             f'{", ".join(map(str, SPLITS))}; OA/AA in %; differences in percentage points, paired by '
             'split; two-sided 95% t-intervals over splits; exact two-sided Wilcoxon. Runner results '
             'are read only from VALIDATED manifests.\n',
             '**Pre-stated reading rule.** An independent benefit of competitive ownership beyond class '
             'budgets is claimed only if both `pre_admission_competitive` and '
             '`class_count_matched_independent` exceed every size-matched label-blind budget control '
             '(proportional, uniform, uncontested) with 95% intervals above zero in the same cell.\n']
    csv_rows = []
    for ds, rho in CELLS:
        res = {}
        for s in SPLITS:
            res[('independent', s)] = summary(ROOT / 'results' / 'experiments' /
                                              f'{INDEPENDENT_FAMILY[(ds, rho)]}_split{s}' / ds / 'summary.json')
            res[('pre_admission_competitive', s)] = summary(prop.get((ds, rho, s), Path('missing')))
            for m in RUNNER:
                res[(m, s)] = runner_result(ds, rho, s, m)
        lines.append(f'\n## {ds}, rho = {rho:.2f}\n')
        lines.append('| method | runs | mean OA | mean AA | pool size | pool purity (%) |')
        lines.append('|---|---|---|---|---|---|')
        for m in ORDER:
            got = [res[(m, s)] for s in SPLITS if res[(m, s)]]
            key = 'independent' if m == 'independent' else m
            p = pools.get((ds, rho, key), [])
            lines.append(f"| {m} | {len(got)} | "
                         + (f"{np.mean([g['oa'] for g in got]):.2f} | {np.mean([g['aa'] for g in got]):.2f}" if got else 'n/a | n/a')
                         + f" | {np.mean([x[0] for x in p]):.0f} | {100 * np.mean([x[1] for x in p]):.1f} |" if p else ' | n/a | n/a |')
        def block(title, pairs):
            lines.append(f'\n{title}\n')
            lines.append('| contrast | meaning | metric | n | mean | wins | 95% CI | Wilcoxon p | per split |')
            lines.append('|---|---|---|---|---|---|---|---|---|')
            for a, b, meaning in pairs:
                for metric in ('oa', 'aa'):
                    pairs_s = [(s, res[(a, s)][metric] - res[(b, s)][metric]) for s in SPLITS
                               if res[(a, s)] and res[(b, s)]]
                    if not pairs_s:
                        lines.append(f'| {a} minus {b} | {meaning} | {metric.upper()} | 0 | n/a | | | | |')
                        continue
                    n, mean, wins, lo, hi, p = paired([d for _, d in pairs_s])
                    lines.append(f"| {a} minus {b} | {meaning} | {metric.upper()} | {n} | {fmt(mean)} | {wins}/{n} | "
                                 f"[{fmt(lo)}, {fmt(hi)}] | {fmt(p, False)} | "
                                 + ', '.join(f'{s}: {d:+.2f}' for s, d in pairs_s) + ' |')
                    if any(r['dataset'] == ds and r['rho'] == rho and r['a'] == a and r['b'] == b
                           and r['metric'] == metric for r in csv_rows):
                        continue
                    csv_rows.append({'dataset': ds, 'rho': rho, 'a': a, 'b': b, 'metric': metric, 'n': n,
                                     'mean': mean, 'wins': wins, 'ci_low': lo, 'ci_high': hi, 'wilcoxon_p': p,
                                     'per_split': json.dumps(dict(pairs_s))})
        # Per-class accuracy (mean over available splits) and an OA validity check.
        pc, mismatch = {}, []
        for m in ORDER:
            for s in SPLITS:
                if res[(m, s)]:
                    out = per_class(res[(m, s)]['path'], ds, s)
                    if out:
                        pc[(m, s)] = out[0]
                        if abs(out[1] - res[(m, s)]['oa']) > 0.01:
                            mismatch.append(f'{m} split {s}: map OA {out[1]:.2f} vs summary {res[(m, s)]["oa"]:.2f}')
        shown = ('independent', 'post_admission_min_score', 'class_count_matched_independent') + BUDGETS + (
            'pre_admission_competitive',)
        lines.append('\nPer-class test accuracy (%; mean over splits with a finished run), and proposed minus each '
                     'budget control (pp):\n')
        lines.append('| class | ' + ' | '.join(shown) + ' | ' + ' | '.join(f'prop - {b.split("_")[1]}' for b in BUDGETS) + ' |')
        lines.append('|---|' + '---|' * (len(shown) + len(BUDGETS)))
        for c, name in enumerate(CLASS_NAMES[ds], start=1):
            cells = []
            for m in shown:
                v = [pc[(m, s)][c] for s in SPLITS if (m, s) in pc and c in pc[(m, s)]]
                cells.append(f'{np.mean(v):.1f}' if v else 'n/a')
            for b in BUDGETS:
                d = [pc[('pre_admission_competitive', s)][c] - pc[(b, s)][c] for s in SPLITS
                     if ('pre_admission_competitive', s) in pc and (b, s) in pc and c in pc[(b, s)]]
                cells.append(f'{np.mean(d):+.1f}' if d else 'n/a')
            lines.append(f'| {name} | ' + ' | '.join(cells) + ' |')
        lines.append('\nValidity: OA recomputed from each prediction map matches summary.json within 0.01 pp'
                     + (' for every run.' if not mismatch else ', EXCEPT: ' + '; '.join(mismatch)))
        block('Proposed minus each configuration:',
              [(a, b, 'proposed vs control') for a, b in CONTRASTS])
        block('Decomposition contrasts:', DECOMPOSITION)
        verdict = []
        for winner in ('pre_admission_competitive', 'class_count_matched_independent'):
            for b in BUDGETS:
                d = [res[(winner, s)]['oa'] - res[(b, s)]['oa'] for s in SPLITS if res[(winner, s)] and res[(b, s)]]
                if len(d) == len(SPLITS):
                    _, _, _, lo, _, _ = paired(d)
                    verdict.append(lo > 0)
                else:
                    verdict.append(None)
        if None in verdict:
            lines.append('\n**Reading rule:** not evaluable yet (budget-control runs incomplete).')
        elif all(verdict):
            lines.append('\n**Reading rule:** satisfied in this cell: ownership-derived budgets exceed every '
                         'size-matched label-blind budget control with intervals above zero.')
        else:
            lines.append('\n**Reading rule:** NOT satisfied in this cell: matched class-budget controls do not '
                         'establish an independent benefit of competitive ownership here.')
    lines += seed_averaged(prop)
    report = OUT / 'reports' / 'CLASS_BUDGET_DECOMPOSITION.md'
    report.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    with open(OUT / 'tables' / 'extensions' / 'CLASS_BUDGET_DECOMPOSITION_PAIRED.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        w.writeheader()
        w.writerows(csv_rows)
    print('\n'.join(lines))
    print(f'\nWrote {report.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
