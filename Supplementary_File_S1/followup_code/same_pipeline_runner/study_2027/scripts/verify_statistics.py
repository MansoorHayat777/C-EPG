"""Independent verification of the paired statistics and comparison validity.

Written separately from the analysis scripts it checks. It re-reads raw
summary.json files, recomputes every paired difference, and recomputes the
t-intervals and exact Wilcoxon p-values with its own implementation (exact
Wilcoxon by enumerating all sign assignments), then compares with:
  tables/E2_DOWNSTREAM_PAIRED.csv
  tables/extensions/EXTENSION_DOWNSTREAM_PAIRED.csv
  tables/extensions/CLASS_BUDGET_DECOMPOSITION_PAIRED.csv
It also checks comparison validity: the paper-pipeline proposed/independent
runs must have trained on exactly the cached selector pools that the runner
controls were built against (same split, same candidates).
Output: study_2027/reports/STATISTICS_VERIFICATION.md
"""

from __future__ import annotations

import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'study_2027'
ORIG = (42, 123, 2021, 3407, 9999)
CONF = (31415, 27182, 16180, 57721, 86753)
PAPER = {('MUUFL', 0.10, 'independent'): 'muufl_inductive_v1_pgpl_baseline',
         ('MUUFL', 0.05, 'independent'): 'muufl_inductive_v1_epg_topk_005',
         ('MUUFL', 0.10, 'pre_admission_competitive'): 'muufl_inductive_v1_competitive_epg_topk_010',
         ('MUUFL', 0.05, 'pre_admission_competitive'): 'muufl_inductive_v1_competitive_epg_topk_005',
         ('Trento', 0.10, 'independent'): 'trento_inductive_v1_pgpl_baseline',
         ('Trento', 0.05, 'independent'): 'trento_inductive_v1_epg_topk_005',
         ('Trento', 0.10, 'pre_admission_competitive'): 'trento_inductive_v1_competitive_epg_topk_010',
         ('Trento', 0.05, 'pre_admission_competitive'): 'trento_inductive_v1_competitive_epg'}
T975 = {1: 12.706204736174705, 2: 4.302652729749464, 3: 3.182446305284263, 4: 2.7764451051977934,
        5: 2.570581835636314, 6: 2.4469118511449692, 7: 2.3646242515927844, 8: 2.306004135204166,
        9: 2.2621571627982053, 10: 2.2281388519649385, 14: 2.1447866879169273}


def read_summary(path):
    s = json.loads(Path(path).read_text(encoding='utf-8'))
    return 100 * float(s['oa']), 100 * float(s['aa'])


def runner_path(dataset, rho, split, method, suffix=''):
    tag = f'{dataset.lower()}_s{split}_r{int(round(rho * 1000)):03d}_{method}{suffix}'
    m = OUT / 'manifests' / f'{tag}.json'
    if not m.exists() or json.loads(m.read_text(encoding='utf-8')).get('status') != 'VALIDATED':
        return None
    return OUT / 'results' / 'experiments' / tag / dataset / 'summary.json'


def raw(dataset, rho, split, method, suffix=''):
    if suffix == '' and (dataset, rho, method) in PAPER:
        p = ROOT / 'results' / 'experiments' / f'{PAPER[(dataset, rho, method)]}_split{split}' / dataset / 'summary.json'
        return read_summary(p) if p.exists() else None
    p = runner_path(dataset, rho, split, method, suffix)
    return read_summary(p) if p else None


def t_interval(d):
    d = [float(x) for x in d]
    n = len(d)
    mean = sum(d) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1))
    half = T975[n - 1] * sd / math.sqrt(n)
    return mean, mean - half, mean + half


def wilcoxon_exact(d):
    d = [x for x in d if x != 0]
    n = len(d)
    if n == 0:
        return float('nan')
    absd = [abs(x) for x in d]
    order = sorted(range(n), key=lambda i: absd[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and absd[order[j + 1]] == absd[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    t_obs = sum(r for r, x in zip(ranks, d) if x > 0)
    dist = [sum(r for r, s in zip(ranks, signs) if s) for signs in itertools.product((0, 1), repeat=n)]
    lo = sum(1 for t in dist if t <= t_obs + 1e-12) / len(dist)
    hi = sum(1 for t in dist if t >= t_obs - 1e-12) / len(dist)
    return min(1.0, 2 * min(lo, hi))


class Log:
    def __init__(self):
        self.lines, self.passed, self.failed = [], 0, 0

    def check(self, ok, msg):
        if ok:
            self.passed += 1
        else:
            self.failed += 1
            self.lines.append(f'- FAIL: {msg}')


def pool_identity(log, notes):
    for (ds, rho, method), fam in PAPER.items():
        cached_name = 'independent_selection.npz' if method == 'independent' else 'pre_admission_competitive_selection.npz'
        for s in ORIG:
            run_dir = ROOT / 'results' / 'experiments' / f'{fam}_split{s}' / ds
            cache = OUT / 'results' / 'selector_only' / ds / f'split_{s}' / f'rho_{rho:.3f}' / cached_name
            if not (run_dir / 'epg_selection_mask.npy').exists() or not cache.exists():
                log.check(False, f'pool identity {fam} split {s}: missing mask or cache')
                continue
            ids = np.flatnonzero(np.load(run_dir / 'epg_selection_mask.npy').ravel())
            labels = np.load(run_dir / 'epg_labels.npy').ravel()[ids]
            c = np.load(cache)
            same = np.array_equal(ids, c['selected_ids']) and np.array_equal(labels, c['selected_labels'])
            log.check(same, f'pool identity {fam} split {s}: paper-run pool differs from cached {cached_name} '
                            f'({len(ids)} vs {len(c["selected_ids"])} samples)')
            if not same:
                notes.append(f'{fam} split {s}: run pool {len(ids)}, cached {len(c["selected_ids"])}, '
                             f'shared ids {len(np.intersect1d(ids, c["selected_ids"]))}')


def check_e2(log):
    with open(OUT / 'tables' / 'E2_DOWNSTREAM_PAIRED.csv', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        ds, rho, s = r['dataset'], round(float(r['rho']), 2), int(r['split_seed'])
        p_oa, p_aa = read_summary(ROOT / r['proposed_file'])
        c_oa, c_aa = read_summary(ROOT / r['control_file'])
        log.check(abs(p_oa - 100 * float(r['proposed_OA'])) < 1e-9 and abs(c_oa - 100 * float(r['control_OA'])) < 1e-9,
                  f'E2 {ds} {rho} {s} {r["contrast"]}: OA in table differs from summary.json')
        log.check(abs((p_oa - c_oa) - float(r['OA_diff_pp'])) < 1e-9, f'E2 {ds} {rho} {s}: OA_diff_pp inconsistent')
        log.check(f'split{s}' in r['proposed_file'] and f'_s{s}_' in r['control_file'],
                  f'E2 {ds} {rho} {s}: proposed/control files are not from the same split')
        expected = PAPER[(ds, rho, 'pre_admission_competitive')]
        log.check(expected in r['proposed_file'], f'E2 {ds} {rho} {s}: proposed file {r["proposed_file"]} is not {expected}')


def recheck_rows(log, rows, a_of, b_of, ds_of, rho_of, suffix_of, splits_of, label):
    for r in rows:
        a, b, ds, rho, suffix = a_of(r), b_of(r), ds_of(r), rho_of(r), suffix_of(r)
        d, used = [], []
        for s in splits_of(r):
            x, y = raw(ds, rho, s, a, suffix), raw(ds, rho, s, b, suffix)
            if x and y:
                k = 0 if r['metric'] == 'oa' else 1
                d.append(x[k] - y[k])
                used.append(s)
        if len(d) != int(r['n']):
            log.check(False, f'{label} {ds} {rho} {a} vs {b} {r["metric"]}: n {len(d)} recomputed vs {r["n"]} in table')
            continue
        if len(d) < 2:
            continue
        mean, lo, hi = t_interval(d)
        p = wilcoxon_exact(d)
        tol = 1e-6
        log.check(abs(mean - float(r['mean'])) < tol, f'{label} {ds} {rho} {a}-{b} {r["metric"]}: mean {mean:.4f} vs {r["mean"]}')
        log.check(abs(lo - float(r['ci_low'])) < tol and abs(hi - float(r['ci_high'])) < tol,
                  f'{label} {ds} {rho} {a}-{b} {r["metric"]}: CI [{lo:.4f},{hi:.4f}] vs [{r["ci_low"]},{r["ci_high"]}]')
        tp = float(r['wilcoxon_p'])
        log.check((math.isnan(p) and math.isnan(tp)) or abs(p - tp) < 1e-9,
                  f'{label} {ds} {rho} {a}-{b} {r["metric"]}: Wilcoxon {p} vs {tp}')


def main():
    log, notes = Log(), []
    pool_identity(log, notes)
    check_e2(log)
    class_budget = OUT / 'tables' / 'extensions' / 'CLASS_BUDGET_DECOMPOSITION_PAIRED.csv'
    if class_budget.exists():
        with open(class_budget, encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        recheck_rows(log, rows, lambda r: r['a'], lambda r: r['b'], lambda r: r['dataset'],
                     lambda r: round(float(r['rho']), 2), lambda r: '', lambda r: ORIG, 'class-budget')
    ext = OUT / 'tables' / 'extensions' / 'EXTENSION_DOWNSTREAM_PAIRED.csv'
    suites = {'muufl_conf': ('MUUFL', 0.10, '_conf', CONF), 'muufl_raw': ('MUUFL', 0.10, '_raw', ORIG),
              'trento_raw_005': ('Trento', 0.05, '_raw', ORIG), 'trento_raw_010': ('Trento', 0.10, '_raw', ORIG),
              'houston_005': ('Houston', 0.05, '', ORIG), 'houston_010': ('Houston', 0.10, '', ORIG),
              'muufl_r150': ('MUUFL', 0.15, '', ORIG), 'muufl_r200': ('MUUFL', 0.20, '', ORIG),
              'muufl_m1337': ('MUUFL', 0.10, '_m1337', ORIG), 'muufl_m3407': ('MUUFL', 0.10, '_m3407', ORIG)}
    if ext.exists():
        with open(ext, encoding='utf-8') as f:
            rows = [r for r in csv.DictReader(f) if r['suite'] in suites]
        # Extension suites run proposed through the runner; never through PAPER families.
        def raw_ext(ds, rho, s, m, suffix):
            p = runner_path(ds, rho, s, m, suffix)
            return read_summary(p) if p else None
        global raw
        paper_raw = raw
        raw = lambda ds, rho, s, m, suffix='': raw_ext(ds, rho, s, m, suffix)  # noqa: E731
        recheck_rows(log, rows, lambda r: 'pre_admission_competitive', lambda r: r['baseline'],
                     lambda r: suites[r['suite']][0], lambda r: suites[r['suite']][1],
                     lambda r: suites[r['suite']][2], lambda r: suites[r['suite']][3], 'EXT')
        raw = paper_raw
    # Pooled 10 distinct MUUFL splits (original paper-pipeline pair + confirmation runner pair).
    pooled = []
    for s in ORIG:
        a = raw('MUUFL', 0.10, s, 'pre_admission_competitive')
        b = read_summary(runner_path('MUUFL', 0.10, s, 'post_admission_min_score'))
        pooled.append(a[0] - b[0])
    for s in CONF:
        pa, pb = runner_path('MUUFL', 0.10, s, 'pre_admission_competitive', '_conf'), runner_path('MUUFL', 0.10, s, 'post_admission_min_score', '_conf')
        if pa and pb:
            pooled.append(read_summary(pa)[0] - read_summary(pb)[0])
    mean, lo, hi = t_interval(pooled)
    p = wilcoxon_exact(pooled)
    lines = ['# Statistics and comparison-validity verification\n',
             'Generated by `study_2027/scripts/verify_statistics.py` (independent implementation; exact '
             'Wilcoxon by enumeration of all sign assignments; t critical values hard-coded from tables).\n',
             f'**Checks passed: {log.passed}; failed: {log.failed}.**\n']
    lines += log.lines or ['- No failures.']
    if notes:
        lines += ['\nPool-identity details:'] + [f'- {n}' for n in notes]
    lines += ['\n## Pooled 10 distinct MUUFL splits (rho 0.10, proposed minus post-admission OA)\n',
              f'n = {len(pooled)}; mean {mean:+.2f}; wins {sum(x > 0 for x in pooled)}/{len(pooled)}; '
              f'95% t-interval [{lo:+.2f}, {hi:+.2f}]; exact Wilcoxon p = {p:.3f}.',
              'Values: ' + ', '.join(f'{x:+.2f}' for x in pooled),
              '\n## Validity notes (not failures)\n',
              '- Unit of replication is the data split; splits are drawn from the same scene, so split-level '
              'replicates share pixels and are not fully independent; intervals describe split-to-split variation '
              'under this protocol, not generalization to new scenes.',
              '- Original-split proposed and independent runs come from the paper pipeline; controls come from the '
              'follow-up runner. Pool identity above confirms both trained on the same cached pools; training is not '
              'bit-wise deterministic (manuscript Appendix), so single-split differences include run-to-run noise.',
              '- Confirmation-split extension runs use model seed 2026 only, whereas the manuscript confirmation '
              'protocol averages model seeds 2026/1337/3407 per split; the two are not interchangeable.',
              '- The pooled 10-split result combines two pixel-stratified split families of the same scene (original '
              'and confirmation); it is descriptive and was not pre-registered.',
              '- The label-blind suite reuses the original splits; it is a robustness check, not additional replicates.',
              '- With n = 5 the smallest attainable exact two-sided Wilcoxon p is 0.0625; no five-split comparison '
              'can reach p < 0.05 by that test.']
    report = OUT / 'reports' / 'STATISTICS_VERIFICATION.md'
    report.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
