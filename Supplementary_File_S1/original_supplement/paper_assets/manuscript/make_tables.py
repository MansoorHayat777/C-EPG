"""Compute every number used in the manuscript tables directly from result files.

Writes paper_assets/manuscript/tables.md. Run from the repository root:
    python paper_assets/manuscript/make_tables.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t, wilcoxon

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / 'results' / 'experiments'
OUT = Path(__file__).resolve().parent / 'tables.md'
SPLITS = {'MUUFL': [31415, 27182, 16180, 57721, 86753], 'Trento': [42, 123, 2021, 3407, 9999]}
DEV = [42, 123, 2021, 3407, 9999]
lines: list[str] = []


def emit(text: str = '') -> None:
    lines.append(text)


def summary(name: str, dataset: str, split: int) -> dict | None:
    path = EXP / f'{name}_split{split}' / dataset / 'summary.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def ci(diffs: list[float]) -> tuple[float, float, float]:
    d = np.asarray(diffs, dtype=float)
    mean = d.mean()
    half = t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float('nan')
    return mean, mean - half, mean + half


def fmt_ci(diffs: list[float]) -> str:
    m, lo, hi = ci(diffs)
    return f'{m:+.2f} [{lo:+.2f}, {hi:+.2f}]'


# ---------------------------------------------------------------- Table 1: main results
emit('### Table 1 (split-level paired results, PGPL vs C-EPG)')
emit()
emit('| Dataset | Metric | PGPL | C-EPG | Δ [95% CI] | Splits won |')
emit('|---|---|---|---|---|---|')
paired = list(csv.DictReader(open(ROOT / 'paper_assets/figure3_quantitative_results/paired_results.csv')))
per_split_oa: dict[str, dict] = {}
for ds in ('MUUFL', 'Trento'):
    for metric in ('oa', 'aa', 'kappa'):
        base, comp, diffs = [], [], []
        for s in SPLITS[ds]:
            b = np.mean([float(r[metric]) for r in paired if r['dataset'] == ds and int(r['split']) == s and r['method'] == 'PGPL']) * 100
            c = np.mean([float(r[metric]) for r in paired if r['dataset'] == ds and int(r['split']) == s and r['method'] == 'C-EPG']) * 100
            base.append(b); comp.append(c); diffs.append(c - b)
        if metric == 'oa':
            per_split_oa[ds] = {'PGPL': base, 'C-EPG': comp, 'diff': diffs}
        emit(f'| {ds} | {metric.upper() if metric != "kappa" else "κ×100"} | {np.mean(base):.2f} | {np.mean(comp):.2f} | '
             f'{fmt_ci(diffs)} | {sum(x > 0 for x in diffs)}/5 |')
emit()
emit('Exact Wilcoxon signed-rank on the five split-level OA differences: '
     + ', '.join(f'{ds} p={wilcoxon(per_split_oa[ds]["C-EPG"], per_split_oa[ds]["PGPL"]).pvalue:.4f}' for ds in ('MUUFL', 'Trento')))
emit()

emit('### Table B1 (per-split OA, PGPL vs C-EPG; MUUFL averaged over 3 model seeds)')
emit()
emit('| Dataset | Split | PGPL | C-EPG | Δ |')
emit('|---|---|---|---|---|')
for ds in ('MUUFL', 'Trento'):
    for i, s in enumerate(SPLITS[ds]):
        d = per_split_oa[ds]
        emit(f'| {ds} | {s} | {d["PGPL"][i]:.2f} | {d["C-EPG"][i]:.2f} | {d["diff"][i]:+.2f} |')
emit()

emit('### Table B2 (run-level analysis; treats model-seed replicates as independent, overstates certainty)')
emit()
for ds in ('MUUFL', 'Trento'):
    rd = [(float(r['oa']), r['method'], int(r['split']), int(r['model_seed'])) for r in paired if r['dataset'] == ds]
    key = {}
    for oa, m, s, ms in rd:
        key.setdefault((s, ms), {})[m] = oa * 100
    diffs = [v['C-EPG'] - v['PGPL'] for v in key.values()]
    emit(f'- {ds}: n={len(diffs)} runs, ΔOA {fmt_ci(diffs)}, wins {sum(x > 0 for x in diffs)}/{len(diffs)}; '
         f'PGPL SD across runs {np.std([v["PGPL"] for v in key.values()], ddof=1):.2f}, C-EPG SD {np.std([v["C-EPG"] for v in key.values()], ddof=1):.2f}')
emit()

# ---------------------------------------------------------------- Table 2: 2x2 factorial
emit('### Table 2 (assignment × budget, OA %, five splits, single model seed 2026)')
emit()
cells = {
    'MUUFL': {('ind', 10): 'muufl_inductive_v1_pgpl_baseline', ('ind', 5): 'muufl_inductive_v1_epg_topk_005',
              ('comp', 5): 'muufl_inductive_v1_competitive_epg_topk_005', ('comp', 10): 'muufl_inductive_v1_competitive_epg_topk_010'},
    'Trento': {('ind', 10): 'trento_inductive_v1_pgpl_baseline', ('ind', 5): 'trento_inductive_v1_epg_topk_005',
               ('comp', 5): 'trento_inductive_v1_competitive_epg', ('comp', 10): 'trento_inductive_v1_competitive_epg_topk_010'},
}
oa_cells: dict[str, dict] = {}
emit('| Dataset | Independent ρ=10% (PGPL) | Independent ρ=5% | Competitive ρ=10% | Competitive ρ=5% (C-EPG) |')
emit('|---|---|---|---|---|')
for ds, spec in cells.items():
    oa_cells[ds] = {}
    row = []
    for key in (('ind', 10), ('ind', 5), ('comp', 10), ('comp', 5)):
        vals = [summary(spec[key], ds, s) for s in DEV]
        if any(v is None for v in vals):
            row.append('pending')
            oa_cells[ds][key] = None
        else:
            arr = [v['oa'] * 100 for v in vals]
            oa_cells[ds][key] = arr
            row.append(f'{np.mean(arr):.2f}')
    emit(f'| {ds} | ' + ' | '.join(row) + ' |')
emit()
emit('| Dataset | Effect | Δ OA, pp [95% CI over splits] | Splits won |')
emit('|---|---|---|---|')
for ds, cell in oa_cells.items():
    contrasts = (
        ('Budget alone (independent 5% − 10%)', ('ind', 5), ('ind', 10)),
        ('Competition at ρ=5% (competitive − independent)', ('comp', 5), ('ind', 5)),
        ('Competition at ρ=10% (competitive − independent)', ('comp', 10), ('ind', 10)),
        ('Budget under competition (competitive 5% − 10%)', ('comp', 5), ('comp', 10)),
        ('Full change (C-EPG − PGPL)', ('comp', 5), ('ind', 10)),
    )
    for label, a, b in contrasts:
        if cell[a] is None or cell[b] is None:
            emit(f'| {ds} | {label} | pending | pending |')
            continue
        diffs = [x - y for x, y in zip(cell[a], cell[b])]
        emit(f'| {ds} | {label} | {fmt_ci(diffs)} | {sum(x > 0 for x in diffs)}/5 |')
emit()
emit('Per-split OA (order: ' + ', '.join(map(str, DEV)) + '):')
emit()
for ds, cell in oa_cells.items():
    for key, arr in cell.items():
        emit(f'- {ds} {key[0]} ρ={key[1]}%: ' + (', '.join(f'{x:.2f}' for x in arr) if arr else 'pending'))
emit()

# ---------------------------------------------------------------- Table 3/4: pool diagnostics
def load(name):
    return list(csv.DictReader(open(ROOT / 'paper_assets/analysis' / name)))


stats = load('conflict_statistics.csv')
emit('### Table 3 (initial pseudo-label pool diagnostics; support-domain ground truth used for diagnostics only; means over 5 splits)')
emit()
emit('| Dataset | ρ | Multi-claimed / claimed pixels | Colliding slots | Non-minimal admissions | Pool size ind → comp | Purity ind → comp |')
emit('|---|---|---|---|---|---|---|')
for ds in ('MUUFL', 'Trento'):
    for rho in ('0.1', '0.05'):
        ind = [r for r in stats if r['dataset'] == ds and r['topk'] == rho and r['mode'] == 'independent']
        com = [r for r in stats if r['dataset'] == ds and r['topk'] == rho and r['mode'] == 'competitive']
        f = lambda rs, k: np.mean([float(r[k]) for r in rs])
        emit(f'| {ds} | {float(rho)*100:.0f}% | {100*f(ind,"gate_multi_class_pixels")/f(ind,"gate_pass_pixels"):.1f}% | '
             f'{100*f(ind,"conflicted_slots")/f(ind,"admitted_slots"):.1f}% | {100*f(ind,"non_minimal_admission"):.1f}% | '
             f'{f(ind,"selected"):.0f} → {f(com,"selected"):.0f} | {100*f(ind,"purity"):.1f}% → {100*f(com,"purity"):.1f}% |')
emit()
emit('Accuracy of non-minimal admissions (instance-pooled over 5 splits; admitted label vs minimum-score owner):')
emit()
for r in [x for x in load('pooled_mechanism.csv') if x['kind'].startswith('non_minimal')]:
    emit(f"- {r['dataset']}, {r['kind'][-6:].replace('rho','rho=')}%: n={int(float(r['n']))}, admitted label {100*float(r['admitted_label_correct']):.1f}% vs owner {100*float(r['owner_label_correct']):.1f}%")
emit()

pooled = load('pooled_mechanism.csv')
emit('### Table 4 (accuracy of resolution rules on disputed instances, i.e. instances passing >=2 class gates; instance-pooled over 5 splits)')
emit()
emit('| Dataset | Disputed instances | Last class wins (PGPL rule) | First class wins | Random claimant | Minimum score (ours) | True class among claimants |')
emit('|---|---|---|---|---|---|---|')
for r in [x for x in pooled if x['kind'] == 'disputed_rules']:
    emit(f"| {r['dataset']} | {int(float(r['n']))} | {100*float(r['last_writer']):.1f}% | {100*float(r['first_writer']):.1f}% | "
         f"{100*float(r['random_claimant']):.1f}% | {100*float(r['min_score']):.1f}% | {100*float(r['true_class_among_claimants']):.1f}% |")
emit()

order = load('order_sensitivity.csv')
emit('### Table B3 (order sensitivity of the independent pool purity, %, mean over splits; random = 20 permutations)')
emit()
emit('| Dataset | ρ | Ascending | Descending | Random (mean ± SD) | Competitive |')
emit('|---|---|---|---|---|---|')
for ds in ('MUUFL', 'Trento'):
    for rho in ('0.1', '0.05'):
        rs = [r for r in order if r['dataset'] == ds and float(r['topk']) == float(rho)]
        f = lambda k: 100 * np.mean([float(r[k]) for r in rs])
        emit(f'| {ds} | {float(rho)*100:.0f}% | {f("purity_ascending"):.1f} | {f("purity_descending"):.1f} | '
             f'{f("purity_random_mean"):.1f} ± {f("purity_random_std"):.1f} | {f("purity_competitive"):.1f} |')
emit()

# ---------------------------------------------------------------- calibration
emit('### Table B4 (calibration, split-level means; lower is better)')
emit()
emit('| Dataset | ECE PGPL | ECE C-EPG | Brier PGPL | Brier C-EPG | Splits with lower ECE |')
emit('|---|---|---|---|---|---|')
cfg = {'MUUFL': [('confirmation_pgpl_baseline', 'confirmation_competitive_epg'), ('confirmation_pgpl_seed1337', 'confirmation_competitive_epg_seed1337'),
                 ('confirmation_pgpl_seed3407', 'confirmation_competitive_epg_seed3407')],
       'Trento': [('pgpl_baseline', 'competitive_epg')]}
for ds, pairs_ in cfg.items():
    e_b, e_c, b_b, b_c = [], [], [], []
    for s in SPLITS[ds]:
        vb = [summary(f'{ds.lower()}_inductive_v1_{b}', ds, s) for b, _ in pairs_]
        vc = [summary(f'{ds.lower()}_inductive_v1_{c}', ds, s) for _, c in pairs_]
        e_b.append(np.mean([v['ece'] for v in vb])); e_c.append(np.mean([v['ece'] for v in vc]))
        b_b.append(np.mean([v['brier'] for v in vb])); b_c.append(np.mean([v['brier'] for v in vc]))
    emit(f'| {ds} | {np.mean(e_b):.3f} | {np.mean(e_c):.3f} | {np.mean(b_b):.3f} | {np.mean(b_c):.3f} | {sum(c < b for b, c in zip(e_b, e_c))}/5 |')
emit()

# ---------------------------------------------------------------- class-wise
emit('### Table B6 (class-wise accuracy, % (mean over splits), PGPL → C-EPG)')
emit()
emit('| Dataset | Class | PGPL | C-EPG | Δ |')
emit('|---|---|---|---|---|')
cw = list(csv.DictReader(open(ROOT / 'paper_figure_inputs/classwise_accuracy.csv')))
for ds in ('MUUFL', 'Trento'):
    names = list(dict.fromkeys(r['class_name'] for r in cw if r['dataset'] == ds))
    for n in names:
        b = float([r for r in cw if r['dataset'] == ds and r['class_name'] == n and r['method'] == 'PGPL'][0]['accuracy']) * 100
        c = float([r for r in cw if r['dataset'] == ds and r['class_name'] == n and r['method'] == 'C-EPG'][0]['accuracy']) * 100
        emit(f'| {ds} | {n} | {b:.1f} | {c:.1f} | {c-b:+.1f} |')
emit()

# ---------------------------------------------------------------- sensitivity (single split, single model seed)
inputs = ROOT / 'paper_figure_inputs'
emit('### Table C1 (threshold sensitivity; independent admission ρ=10%, one split, one model seed; OA %)')
emit()
th = list(csv.DictReader(open(inputs / 'threshold_sensitivity.csv')))
for ds, split in (('MUUFL', '31415'), ('Trento', '42')):
    rows_ = [r for r in th if r['dataset'] == ds]
    sam = sorted({float(r['t_sam']) for r in rows_}); hh = sorted({float(r['t_h']) for r in rows_})
    emit(f'**{ds} (split {split})** rows: τ_sam (rad); columns: τ_h')
    emit()
    emit('| τ_sam \ τ_h | ' + ' | '.join(f'{v:g}' for v in hh) + ' |')
    emit('|---|' + '---|' * len(hh))
    for a in sam:
        emit(f'| {a:g} | ' + ' | '.join(f'{100*float([r for r in rows_ if float(r["t_sam"])==a and float(r["t_h"])==b][0]["oa"]):.1f}' for b in hh) + ' |')
    emit()
emit('### Table C2 (patch size; competitive ρ=10%, one split, one model seed; OA % / AA % / κ×100)')
emit()
pt = list(csv.DictReader(open(inputs / 'patch_size_sensitivity.csv')))
emit('| Dataset | Patch | OA | AA | κ×100 |')
emit('|---|---|---|---|---|')
for r in pt:
    emit(f'| {r["dataset"]} | {r["patch_size"]} | {100*float(r["oa"]):.1f} | {100*float(r["aa"]):.1f} | {100*float(r["kappa"]):.1f} |')
emit()
emit('### Table C3 (admission budget ρ × COU quota Q; competitive, one split, one model seed; OA %)')
emit()
cu = list(csv.DictReader(open(inputs / 'curriculum_sensitivity.csv')))
for ds in ('MUUFL', 'Trento'):
    rows_ = [r for r in cu if r['dataset'] == ds]
    quotas = sorted({int(float(r['quota'])) for r in rows_})
    emit(f'**{ds}** rows: ρ; columns: Q')
    emit()
    emit('| ρ \ Q | ' + ' | '.join(map(str, quotas)) + ' |')
    emit('|---|' + '---|' * len(quotas))
    for a in sorted({float(r['top_k']) for r in rows_}):
        emit(f'| {a:g} | ' + ' | '.join(f'{100*float([r for r in rows_ if float(r["top_k"])==a and int(float(r["quota"]))==q][0]["oa"]):.1f}' for q in quotas) + ' |')
    emit()

OUT.write_text('\n'.join(lines), encoding='utf-8')
print('wrote', OUT)
