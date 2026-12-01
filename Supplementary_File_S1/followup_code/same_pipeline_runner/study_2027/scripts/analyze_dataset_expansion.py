"""Paired downstream analysis for the Augsburg dataset expansion.

Same statistics as EXTENSION_DOWNSTREAM.md and CLASS_BUDGET_DECOMPOSITION.md: paired by
split, proposed (pre_admission_competitive) minus each control including the
three label-blind budget controls, two-sided 95% t-interval (df = n - 1), exact
two-sided Wilcoxon (analyze_extension_downstream.paired, imported read-only),
OA and AA, per-split differences, the class-budget decomposition contrasts and pre-stated
reading rule (analyze_class_budget_decomposition.DECOMPOSITION), per-class accuracy with
an OA validity check, and selector-only pool statistics. The two protocols are
reported in separate sections. Each protocol also gets a seed-averaged section for
rho 0.10 (model seeds 2026 / 1337 / 3407 for the four methods of the 'seeds' stage,
seed 2026 for the other two budget controls; OA averaged within a split, then
paired), with the pre-stated reading rule of CLASS_BUDGET_DECOMPOSITION.md. A control that
cannot be constructed on a split is named, and the rule is evaluated on the
available splits. Reads only runs whose manifest is VALIDATED, so it can be rerun
while jobs are in progress.

Outputs (new files):
  study_2027/reports/AUGSBURG_DOWNSTREAM.md
  study_2027/tables/extensions/AUGSBURG_DOWNSTREAM_RUNS.csv    (once runs exist)
  study_2027/tables/extensions/AUGSBURG_DOWNSTREAM_PAIRED.csv  (once runs exist)
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
import sys

import numpy as np
import scipy.io as sio

sys.path.insert(0, str(Path(__file__).resolve().parent))
import expansion_lib as xl  # noqa: E402
from analyze_extension_downstream import paired  # noqa: E402  (read-only reuse)
from analyze_class_budget_decomposition import DECOMPOSITION  # noqa: E402  (read-only reuse)
from config_epg import DATASET_CONFIG, get_epg_config  # noqa: E402

OUT, ROOT = xl.OUT, xl.ROOT
PRE = xl.PROPOSED
METHODS = xl.DOWNSTREAM_METHODS
CLASS_NAMES = DATASET_CONFIG[xl.DATASET]['class_names']
REPORT = OUT / 'reports' / 'AUGSBURG_DOWNSTREAM.md'
TABLES = OUT / 'tables' / 'extensions'
_TEST = {}


def fmt(x, signed=True):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return 'n/a'
    return f'{x:+.2f}' if signed else f'{x:.3f}'


def constructible(pkey, split, rho, method):
    """False when the selector stage ran but could not build this control on the split."""
    return xl.selection_state(xl.job_spec(pkey, split, rho, method)) != xl.NOT_CONSTRUCTIBLE


def not_constructible_note(pkey, rho, methods):
    """'<method> is not constructible on split(s) ...' for every listed method that lacks a split."""
    parts = []
    for m in methods:
        miss = [s for s in xl.SPLITS if not constructible(pkey, s, rho, m)]
        if miss:
            parts.append(f'{m} cannot be constructed on split{"s" if len(miss) > 1 else ""} '
                         f'{", ".join(map(str, miss))}')
    return '; '.join(parts)


def rule_verdict(label, verdicts, pending, nc_note):
    """Reading-rule sentence. `verdicts`: CI-above-zero booleans of the comparisons that have every run
    they need on the splits where both methods are constructible; `pending`: comparisons still missing runs."""
    scope = (f' Evaluated on the available splits: {nc_note}, so the comparisons involving it use the remaining '
             'splits; all other comparisons use all five.' if nc_note else '')
    if pending:
        later = (f' Once complete it is evaluated on the available splits ({nc_note}; the comparisons involving it '
                 'use the remaining splits).' if nc_note else '')
        return (f'\n**{label}** (rule of CLASS_BUDGET_DECOMPOSITION.md): not evaluable yet: runs missing for '
                f'{pending} comparison(s) of the proposed method and class_count_matched against the budget '
                f'controls.{later}')
    if all(verdicts):
        return (f'\n**{label}:** satisfied in this cell: the proposed method and class_count_matched both exceed '
                f'every size-matched label-blind budget control with 95% intervals above zero.{scope}')
    return (f'\n**{label}:** NOT satisfied in this cell: matched label-blind class-budget controls do not '
            f'establish an independent benefit of competitive ownership here.{scope}')


def load_run(pkey, split, rho, method, model_seed=xl.MODEL_SEED):
    t = xl.tag(pkey, split, rho, method, model_seed)
    manifest_path = OUT / 'manifests' / f'{t}.json'
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('status') != 'VALIDATED':
        return None
    folder = OUT / 'results' / 'experiments' / t / xl.DATASET
    summary = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
    minutes = (datetime.fromisoformat(manifest['finished_utc']) -
               datetime.fromisoformat(manifest['started_utc'])).total_seconds() / 60
    return {'tag': t, 'minutes': minutes, 'oa': 100 * float(summary['oa']), 'aa': 100 * float(summary['aa']),
            'kappa': 100 * float(summary['kappa']), 'folder': folder}


def per_class(run, pkey, split):
    """Per-class test accuracy (%) and OA recomputed from the run's prediction map."""
    pred_path = run['folder'] / 'full_inference_map.npy'
    if not pred_path.exists():
        return None
    key = (pkey, split)
    if key not in _TEST:
        _TEST[key] = sio.loadmat(xl.split_dir(pkey, split) / 'test_mask.mat')['test_mask'].astype(int)
    pred, test = np.load(pred_path).astype(int), _TEST[key]
    labelled = test > 0
    acc = {c: 100 * float(np.mean(pred[test == c] == c)) for c in range(1, len(CLASS_NAMES) + 1)
           if np.any(test == c)}
    return acc, 100 * float(np.mean(pred[labelled] == test[labelled]))


def read_table(path):
    if not path.exists():
        return []
    with open(path, encoding='utf-8') as f:
        return list(csv.DictReader(f))


def contrast_rows(res, splits, a, b, metric):
    return [(s, res[(a, s)][metric] - res[(b, s)][metric]) for s in splits if res[(a, s)] and res[(b, s)]]


def contrast_line(label, metric, pairs, meaning=None):
    r = paired([d for _, d in pairs])
    per_split = ', '.join(f'{s}: {d:+.2f}' for s, d in pairs)
    lead = f'| {label} | {meaning} ' if meaning is not None else f'| {label} '
    return r, (lead + f"| {metric.upper()} | {r['n']} | {fmt(r['mean'])} | {r['wins']}/{r['n']} | "
               f"[{fmt(r['ci_low'])}, {fmt(r['ci_high'])}] | {fmt(r['wilcoxon_p'], False)} | {per_split} |")


def selector_lines(pkey, rho):
    label_blind = xl.PROTOCOLS[pkey]['candidate_mask'] == 'raw_data'
    rows = [r for r in read_table(xl.selector_table(pkey)) if abs(float(r['rho']) - rho) < 1e-9]
    brows = [r for r in read_table(xl.budget_table(pkey)) if abs(float(r['rho']) - rho) < 1e-9]
    if not rows:
        return ['\nSelector-only tables not found; run `run_dataset_expansion.py --stage selector`.']
    lines = ['\nSelector-only pool statistics (means over the five splits; split 42 in brackets):\n',
             '| method | pool size | contested candidates | contested among admitted | '
             + ('labelled pixels in pool | purity on labelled (%) |' if label_blind else 'pool purity (%) |'),
             '|---|---|---|---|---|' + ('---|' if label_blind else '')]

    def cell(values, split42, digits=0):
        if not values:
            return 'n/a'
        s42 = f' [{split42:.{digits}f}]' if split42 is not None else ''
        return f'{np.mean(values):.{digits}f}{s42}'

    for m in METHODS:
        if m in xl.BUDGETS:
            sub = [r for r in brows if r['control'] == m]
            if not sub:
                continue
            s42 = [r for r in sub if int(r['split']) == 42]
            sizes = [int(r['selected']) for r in sub]
            purity = [100 * float(r['pool_purity']) for r in sub if r['pool_purity'] != '']
            p42 = (100 * float(s42[0]['pool_purity']) if s42 and s42[0]['pool_purity'] != '' else None)
            tail = (' n/a | n/a |' if label_blind else f' {cell(purity, p42, 1)} |')
            lines.append(f'| {m} | {cell(sizes, int(s42[0]["selected"]) if s42 else None)} | (as above) | n/a |{tail}')
            continue
        sub = [r for r in rows if r['method'] == m]
        if not sub:
            lines.append(f'| {m} | not constructible | | | |' + (' |' if label_blind else ''))
            continue
        s42 = [r for r in sub if int(r['split_seed']) == 42]
        g42 = (lambda k: float(s42[0][k]) if s42 and s42[0][k] != '' else None)
        cells = [cell([int(r['unique_selected']) for r in sub], g42('unique_selected')),
                 cell([int(r['multi_claimed_eligible']) for r in sub], g42('multi_claimed_eligible')),
                 cell([int(r['multi_admitted_before_dedup']) for r in sub], g42('multi_admitted_before_dedup'))]
        if label_blind:
            cells.append(cell([int(r['labelled_in_pool']) for r in sub], g42('labelled_in_pool')))
            pur = [100 * float(r['purity_on_labelled']) for r in sub if r['purity_on_labelled'] != '']
            p42 = g42('purity_on_labelled')
            cells.append(cell(pur, 100 * p42 if p42 is not None else None, 1))
        else:
            pur = [100 * float(r['pool_purity']) for r in sub]
            p42 = g42('pool_purity')
            cells.append(cell(pur, 100 * p42 if p42 is not None else None, 1))
        missing = sorted(set(xl.SPLITS) - {int(r['split_seed']) for r in sub})
        label = m if not missing else f'{m} ({len(sub)} splits; not constructible on {", ".join(map(str, missing))})'
        lines.append(f'| {label} | ' + ' | '.join(cells) + ' |')
    if brows:
        short = [int(r['shortfall']) for r in brows]
        lines.append(f'\nBudget controls are size-matched to the proposed pool (shortfall over all splits: '
                     f'max {max(short)}); budgets use only candidate claims and costs.')
    if label_blind:
        lines.append('Pool purity is not defined for label-blind candidates (most are unlabelled pixels); the '
                     'labelled part is the released training map minus seeds and is shown only for information. '
                     'Purity is computed after selection and never used by it.')
    return lines


def section(pkey, rho, run_rows, paired_rows):
    splits = xl.SPLITS
    res = {(m, s): load_run(pkey, s, rho, m) for m in METHODS for s in splits}
    done = sum(r is not None for r in res.values())
    lines = [f'\n### rho = {rho:.2f}\n']
    if done == 0:
        lines.append(f'No validated runs yet (0 of {len(splits) * len(METHODS)}).')
        return lines + selector_lines(pkey, rho)
    lines.append(f'Validated runs: {done} of {len(splits) * len(METHODS)} (a control that cannot be constructed on a '
                 'split, or a run not finished yet, is shown as n/a).\n')
    lines.append('OA (%) per split:\n')
    lines.append('| split | ' + ' | '.join(METHODS) + ' |')
    lines.append('|---|' + '---|' * len(METHODS))
    for s in splits:
        cells = []
        for m in METHODS:
            r = res[(m, s)]
            cells.append('n/a' if r is None else f"{r['oa']:.2f}")
            if r is not None:
                run_rows.append({'protocol': pkey, 'model_seed': xl.MODEL_SEED, 'protocol_name': xl.PROTOCOLS[pkey]['protocol'], 'rho': rho,
                                 'split': s, 'method': m, 'tag': r['tag'], 'oa': round(r['oa'], 4),
                                 'aa': round(r['aa'], 4), 'kappa': round(r['kappa'], 4),
                                 'wall_minutes': round(r['minutes'], 2)})
        lines.append(f'| {s} | ' + ' | '.join(cells) + ' |')
    for metric in ('oa', 'aa'):
        means = []
        for m in METHODS:
            got = [res[(m, s)][metric] for s in splits if res[(m, s)]]
            means.append(f'{np.mean(got):.2f} ({len(got)})' if got else 'n/a')
        lines.append(f'| mean {metric.upper()} (runs) | ' + ' | '.join(means) + ' |')
    lines.append('\nProposed (pre_admission_competitive) minus each control, pp, paired by split:\n')
    lines.append('| proposed minus | metric | n | mean | wins | 95% CI | Wilcoxon p | per split |')
    lines.append('|---|---|---|---|---|---|---|---|')
    for base in METHODS[1:]:
        for metric in ('oa', 'aa'):
            pairs = contrast_rows(res, splits, PRE, base, metric)
            if not pairs:
                lines.append(f'| {base} | {metric.upper()} | 0 | n/a | | | | |')
                continue
            r, line = contrast_line(base, metric, pairs)
            lines.append(line)
            paired_rows.append({'analysis': 'model_seed_2026', 'protocol': pkey, 'rho': rho, 'a': PRE, 'b': base, 'metric': metric, **r,
                                'per_split': json.dumps(dict(pairs))})
    lines.append('\nDecomposition contrasts (as in CLASS_BUDGET_DECOMPOSITION.md):\n')
    lines.append('| contrast | meaning | metric | n | mean | wins | 95% CI | Wilcoxon p | per split |')
    lines.append('|---|---|---|---|---|---|---|---|---|')
    for a, b, meaning in DECOMPOSITION:
        for metric in ('oa', 'aa'):
            pairs = contrast_rows(res, splits, a, b, metric)
            if not pairs:
                lines.append(f'| {a} minus {b} | {meaning} | {metric.upper()} | 0 | n/a | | | | |')
                continue
            r, line = contrast_line(f'{a} minus {b}', metric, pairs, meaning)
            lines.append(line)
            if not (a == PRE and b in METHODS[1:]):
                paired_rows.append({'analysis': 'model_seed_2026', 'protocol': pkey, 'rho': rho, 'a': a, 'b': b, 'metric': metric, **r,
                                    'per_split': json.dumps(dict(pairs))})
    verdicts, pending = [], 0
    for winner in (PRE, 'class_count_matched_independent'):
        for b in xl.BUDGETS:
            avail = [s for s in splits if constructible(pkey, s, rho, winner) and constructible(pkey, s, rho, b)]
            d = [x for s, x in contrast_rows(res, splits, winner, b, 'oa') if s in avail]
            if len(d) < len(avail) or len(d) < 2:
                pending += 1
            else:
                verdicts.append(paired(d)['ci_low'] > 0)
    lines.append(rule_verdict('Reading rule', verdicts, pending,
                              not_constructible_note(pkey, rho, (PRE, 'class_count_matched_independent') + xl.BUDGETS)))
    pc, mismatch = {}, []
    for m in METHODS:
        for s in splits:
            if res[(m, s)]:
                got = per_class(res[(m, s)], pkey, s)
                if got:
                    pc[(m, s)] = got[0]
                    if abs(got[1] - res[(m, s)]['oa']) > 0.01:
                        mismatch.append(f'{m} split {s}: map OA {got[1]:.2f} vs summary {res[(m, s)]["oa"]:.2f}')
    lines.append('\nPer-class test accuracy (%; mean over splits with a finished run) and proposed minus each budget '
                 'control (pp):\n')
    lines.append('| class | ' + ' | '.join(METHODS) + ' | ' + ' | '.join(f'prop - {b.split("_")[1]}' for b in xl.BUDGETS) + ' |')
    lines.append('|---|' + '---|' * (len(METHODS) + len(xl.BUDGETS)))
    for c, name in enumerate(CLASS_NAMES, start=1):
        cells = []
        for m in METHODS:
            v = [pc[(m, s)][c] for s in splits if (m, s) in pc and c in pc[(m, s)]]
            cells.append(f'{np.mean(v):.1f}' if v else 'n/a')
        for b in xl.BUDGETS:
            d = [pc[(PRE, s)][c] - pc[(b, s)][c] for s in splits
                 if (PRE, s) in pc and (b, s) in pc and c in pc[(b, s)]]
            cells.append(f'{np.mean(d):+.1f}' if d else 'n/a')
        lines.append(f'| {c} {name} | ' + ' | '.join(cells) + ' |')
    lines.append('\nValidity: OA recomputed from each prediction map and the split test mask matches summary.json '
                 'within 0.01 pp' + (' for every run.' if not mismatch else ', EXCEPT: ' + '; '.join(mismatch)))
    lines.append('\n| method | runs | mean wall-clock per job (min) |')
    lines.append('|---|---|---|')
    for m in METHODS:
        mins = [res[(m, s)]['minutes'] for s in splits if res[(m, s)]]
        lines.append(f'| {m} | {len(mins)} | ' + (f'{np.mean(mins):.2f}' if mins else 'n/a') + ' |')
    return lines + selector_lines(pkey, rho)


SEED_RHO = xl.SEED_STAGE_RHOS[0]
SEED_ALL = (xl.MODEL_SEED,) + tuple(xl.SEED_STAGE_SEEDS)
# Methods in the seed-averaged section: the four replicated ones plus the two budget controls that are run
# with model seed 2026 only (so that the reading rule can compare against every budget control).
SEED_SECTION_METHODS = xl.SEED_STAGE_METHODS + tuple(b for b in xl.BUDGETS if b not in xl.SEED_STAGE_METHODS)


def planned_seeds(method):
    return SEED_ALL if method in xl.SEED_STAGE_METHODS else (xl.MODEL_SEED,)


def seed_averaged(pkey, run_rows, paired_rows):
    """rho 0.10, OA averaged over model seeds within each split, then paired over splits."""
    rho, splits = SEED_RHO, xl.SPLITS
    replicated = ', '.join(xl.SEED_STAGE_METHODS)
    single = ', '.join(b for b in SEED_SECTION_METHODS if b not in xl.SEED_STAGE_METHODS)
    lines = [f'\n### rho = {rho:.2f}, averaged over model seeds {" / ".join(map(str, SEED_ALL))}\n',
             '**Pre-stated analysis and reading rule (2026-11-08, written into this report before any Augsburg '
             'training run existed).** Training is not bit-wise deterministic (the audit found that byte-identical '
             'training pools with the same model seed differed by up to 8.28 pp OA), so the rho 0.10 cell is '
             f'replicated in a separate, final stage: {replicated} are also run with model seeds '
             f'{" and ".join(map(str, xl.SEED_STAGE_SEEDS))} (tags `..._m<seed>`). '
             f'{single} are run with model seed {xl.MODEL_SEED} only and enter this section with that single run. '
             'Within each split, OA is averaged over the available model seeds of each method; paired contrasts are '
             'taken over the split means (two-sided 95% t-interval, df = n - 1; exact two-sided Wilcoxon). Reading '
             'rule, the same as in CLASS_BUDGET_DECOMPOSITION.md: an independent benefit of competitive ownership beyond '
             'class budgets is claimed for this cell only if both pre_admission_competitive and '
             'class_count_matched_independent exceed EVERY size-matched label-blind budget control (proportional, '
             'uniform, uncontested) with 95% intervals above zero, on these seed-averaged values; otherwise the '
             'report states that matched class-budget controls do not establish an independent benefit of '
             'competitive ownership. The rule is evaluated once every split on which both methods of a comparison '
             'can be constructed has all planned runs (3 seeds for replicated methods, 1 for the others). If a '
             'control cannot be constructed on a split, the rule is evaluated on the available splits and the '
             'missing split is named. The single-seed (2026) section above is kept unchanged.'
             + (' For this protocol the five "splits" share one test set and differ only in their seeds, so the '
                'intervals and p-values are descriptive summaries, not inference.' if pkey == 'released' else '')
             + '\n']
    vals, any_run = {}, False
    for m in SEED_SECTION_METHODS:
        for s in splits:
            got = []
            for seed in planned_seeds(m):
                r = load_run(pkey, s, rho, m, seed)
                if r:
                    got.append(r['oa'])
                    any_run = True
                    if seed != xl.MODEL_SEED:
                        run_rows.append({'protocol': pkey, 'model_seed': seed,
                                         'protocol_name': xl.PROTOCOLS[pkey]['protocol'], 'rho': rho, 'split': s,
                                         'method': m, 'tag': r['tag'], 'oa': round(r['oa'], 4),
                                         'aa': round(r['aa'], 4), 'kappa': round(r['kappa'], 4),
                                         'wall_minutes': round(r['minutes'], 2)})
            vals[(m, s)] = got
    lines.append('| method | planned seeds | runs (seeds x splits) | mean OA over split means | '
                 'mean within-split seed SD (pp) |')
    lines.append('|---|---|---|---|---|')
    for m in SEED_SECTION_METHODS:
        means = [np.mean(vals[(m, s)]) for s in splits if vals[(m, s)]]
        sds = [np.std(vals[(m, s)], ddof=1) for s in splits if len(vals[(m, s)]) > 1]
        planned = len(planned_seeds(m)) * sum(constructible(pkey, s, rho, m) for s in splits)
        lines.append(f'| {m} | {", ".join(map(str, planned_seeds(m)))} | '
                     f'{sum(len(vals[(m, s)]) for s in splits)} of {planned} | '
                     + (f'{np.mean(means):.2f}' if means else 'n/a') + ' | '
                     + (f'{np.mean(sds):.2f}' if sds else 'n/a') + ' |')
    if not any_run:
        lines.append('\nNo validated runs yet; contrasts and the verdict appear once runs exist.')
    lines.append('\n| contrast | n splits | min seeds per split | mean | wins | 95% CI | Wilcoxon p | per split |')
    lines.append('|---|---|---|---|---|---|---|---|')
    pairs = [(PRE, b) for b in SEED_SECTION_METHODS if b != PRE] + [
        ('class_count_matched_independent', b) for b in xl.BUDGETS]
    verdicts, pending = [], 0
    for a, b in pairs:
        avail = [s for s in splits if constructible(pkey, s, rho, a) and constructible(pkey, s, rho, b)]
        complete = [s for s in avail if len(vals[(a, s)]) == len(planned_seeds(a))
                    and len(vals[(b, s)]) == len(planned_seeds(b))]
        d = [(s, float(np.mean(vals[(a, s)]) - np.mean(vals[(b, s)]))) for s in splits
             if vals[(a, s)] and vals[(b, s)]]
        if b in xl.BUDGETS:
            if len(complete) < len(avail) or len(avail) < 2:
                pending += 1
            else:
                verdicts.append(paired([x for s, x in d if s in avail])['ci_low'] > 0)
        if not d:
            lines.append(f'| {a} minus {b} | 0 | | n/a | | | | |')
            continue
        r = paired([x for _, x in d])
        seeds_min = min(min(len(vals[(a, s)]), len(vals[(b, s)])) for s, _ in d)
        lines.append(f"| {a} minus {b} | {r['n']} | {seeds_min} | {fmt(r['mean'])} | {r['wins']}/{r['n']} | "
                     f"[{fmt(r['ci_low'])}, {fmt(r['ci_high'])}] | {fmt(r['wilcoxon_p'], False)} | "
                     + ', '.join(f'{s}: {x:+.2f}' for s, x in d) + ' |')
        paired_rows.append({'analysis': 'seed_averaged', 'protocol': pkey, 'rho': rho, 'a': a, 'b': b, 'metric': 'oa',
                            **r, 'per_split': json.dumps(dict(d))})
    lines.append(rule_verdict('Reading rule (seed-averaged)', verdicts, pending,
                              not_constructible_note(pkey, rho, (PRE, 'class_count_matched_independent') + xl.BUDGETS)))
    return lines


def main():
    cfg = get_epg_config(xl.DATASET)
    thr = {p: xl.thresholds(p) for p in xl.PROTOCOLS}
    lines = ['# Augsburg downstream results (dataset expansion)\n',
             'Generated by `study_2027/scripts/analyze_dataset_expansion.py` from VALIDATED manifests only. '
             'OA/AA in percent; differences are proposed (pre_admission_competitive) minus control, in percentage '
             'points, paired by split. CI is a two-sided 95% t interval (df = n - 1); Wilcoxon is exact two-sided '
             '(the minimum attainable p with n = 5 is 0.0625).\n',
             'Setup: S2FL Augsburg HSI (180 bands) + DSM; K = 5 seeds per class; EPG thresholds per protocol, each a '
             'label-free quantile transfer of PGPL\'s published values (a documented choice, not a PGPL setting: '
             f'`THRESHOLD_CALIBRATION.md`): Protocol A T_sam = {thr["pixel"]["T_sam"]}, T_h = {thr["pixel"]["T_h"]} '
             f'(config_epg.py); Protocol B T_sam = {thr["released"]["T_sam"]}, T_h = {thr["released"]["T_h"]} '
             '(calibrated on its own candidate domain without any released test pixel; passed with --epg-t-sam / '
             f'--epg-t-h and recorded in each manifest); lambda_epg = {cfg["lambda_epg"]}; patch size {xl.PATCH} '
             f'(PGPL base default). Model seeds: {xl.MODEL_SEED} for every split, rho and method (the grid); at rho '
             f'{SEED_RHO:.2f}, {", ".join(xl.SEED_STAGE_METHODS)} are also run with model seeds '
             f'{" and ".join(map(str, xl.SEED_STAGE_SEEDS))} (seeds stage) and analysed in a seed-averaged section. '
             'Runs: `study_2027/scripts/run_dataset_expansion.py`.\n',
             'The two protocols answer different questions and are never pooled: A is the same pixel-stratified '
             'design as the submitted protocols; B uses the released, geographically separated training/testing '
             'maps.\n']
    run_rows, paired_rows = [], []
    for pkey in ('pixel', 'released'):
        spec = xl.PROTOCOLS[pkey]
        lines.append(f'\n## {spec["title"]}\n')
        lines.append(spec['note'] + '\n')
        for rho in xl.DOWNSTREAM_RHOS:
            lines += section(pkey, rho, run_rows, paired_rows)
        lines += seed_averaged(pkey, run_rows, paired_rows)
    lines.append('\nWall-clock is the full training job (selection from cached candidate scores, three-stage '
                 'training, evaluation) on one GPU, run sequentially.')
    for name, rows in (('AUGSBURG_DOWNSTREAM_RUNS.csv', run_rows), ('AUGSBURG_DOWNSTREAM_PAIRED.csv', paired_rows)):
        if rows:
            xl.write_csv(TABLES / name, rows)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    shown = REPORT.relative_to(ROOT) if REPORT.is_relative_to(ROOT) else REPORT
    print(f'Wrote {shown} ({len(run_rows)} validated runs, {len(paired_rows)} paired contrasts)')


if __name__ == '__main__':
    main()
