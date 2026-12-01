"""Analyse the G1 (pool dynamics) and G2 (lambda sweep) runs. CPU only, read-only.

Reads every VALIDATED manifest in electronics_revision/results/gpu/manifests (smoke runs are
ignored unless --smoke), the per-run pool logs and full_inference_map.npy, and writes
  electronics_revision/results/gpu/analysis/
      g1_pool_dynamics.csv        per run x snapshot x class: count, purity by origin
      g1_class_accuracy.csv       per run x class: test accuracy
      g1_classwise_summary.csv    per dataset x class: before/after counts, purity, accuracy change
      g2_lambda.csv               per run: lambda, OA, initial-pool purity
      GPU_SUMMARY.md              tables for the response letter
Statistics follow the manuscript: model seeds are averaged within a split, then paired
differences get a two-sided 95% t-interval over the five splits.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
GPU = ROOT / 'electronics_revision' / 'results' / 'gpu'
OUT = GPU / 'analysis'
FOCUS = {'MUUFL': (6, 9), 'Trento': (1, 5)}  # Water, Sidewalk; Apple trees, Vineyard


def class_names(dataset):
    from config_epg import DATASET_CONFIG
    return DATASET_CONFIG[dataset]['class_names']


def tci(d):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return (float(d.mean()) if len(d) else float('nan')), float('nan'), float('nan'), len(d)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    h = stats.t.ppf(0.975, len(d) - 1) * se
    return float(m), float(m - h), float(m + h), len(d)


def fmt(t, nd=2):
    m, lo, hi, n = t
    if not np.isfinite(lo):
        return f'{m:+.{nd}f} (n={n})'
    return f'{m:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]'


_TEST = {}


def test_labels(dataset, split):
    key = (dataset, split)
    if key not in _TEST:
        from dataset_epg import load_data
        os.environ[f'PGPL_{dataset.upper()}_SPLIT_DIR'] = str(ROOT / 'protocols' / f'{dataset}-Inductive-v1' / f'split_{split}')
        with contextlib.redirect_stdout(io.StringIO()):
            _, _, _, test, gt = load_data(dataset)
        mask = np.asarray(test) != 0
        _TEST[key] = (mask, np.asarray(gt)[mask].astype(np.int64))
    return _TEST[key]


def load_runs(smoke):
    runs = []
    for m in sorted((GPU / 'manifests').glob('*.json')):
        man = json.loads(m.read_text(encoding='utf-8'))
        if man.get('status') != 'VALIDATED' or bool(man.get('smoke')) != smoke:
            continue
        j = man['job']
        out_dir = ROOT / man['output_dir']
        summary = json.loads((out_dir / 'summary.json').read_text(encoding='utf-8'))
        runs.append(dict(tag=j['tag'], group=j['group'], dataset=j['dataset'], split=int(j['split']),
                         method=j['method'], seed=int(j['seed']), lam=float(j['lam']),
                         OA=100 * summary['oa'], AA=100 * summary['aa'], kappa=100 * summary['kappa'],
                         out_dir=out_dir, pool_log=ROOT / man['pool_log'], seconds=man.get('seconds'),
                         cache=Path(j['cache']), source=man.get('source_sha256', {})))
    return runs


_CONTESTED = {}


def contested_ids(cache_path):
    """Pixel ids that pass the gates of two or more classes (from the run's candidate cache)."""
    key = str(cache_path)
    if key not in _CONTESTED:
        ids = np.load(cache_path)['candidate_ids']
        u, c = np.unique(ids, return_counts=True)
        _CONTESTED[key] = u[c > 1]
    return _CONTESTED[key]


def snapshots(path):
    z = np.load(path)
    meta = json.loads(str(z['meta']))['snapshots']
    o = z['offsets']
    for i, m in enumerate(meta):
        s = slice(o[i], o[i + 1])
        yield i, m, z['labels'][s].astype(np.int64), z['status'][s], z['gt'][s].astype(np.int64)


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def per_split_mean(rows, key, value):
    """Average `value` over model seeds within (key..., split)."""
    acc = defaultdict(list)
    for r in rows:
        acc[key(r)].append(r[value])
    return {k: float(np.mean(v)) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true', help='analyse the smoke-test runs instead')
    a = ap.parse_args()
    runs = load_runs(a.smoke)
    if not runs:
        sys.exit('No validated runs found.')
    md = [f'# GPU runs G1/G2: analysis ({len(runs)} validated runs{", SMOKE TEST" if a.smoke else ""})\n']
    P = md.append
    common = set.intersection(*[set(r['source']) for r in runs]) if runs else set()
    revisions = {tuple(sorted((k, r['source'][k]) for k in common)) for r in runs}
    if len(revisions) > 1:
        changed = sorted({k for k in common if len({r['source'][k] for r in runs}) > 1})
        P(f'**WARNING:** runs come from {len(revisions)} different source revisions (files: {", ".join(changed)}).\n')
    else:
        P(f'All runs share one source revision ({len(common)} files hashed).\n')

    # ------------------------------------------------------------------ per-run extraction
    dyn, acc_rows = [], []
    for r in runs:
        K = len(class_names(r['dataset']))
        for i, m, lab, st, gt in snapshots(r['pool_log']):
            pseudo = st != 0
            for k in range(1, K + 1):
                sel = pseudo & (lab == k)
                row = dict(tag=r['tag'], group=r['group'], dataset=r['dataset'], split=r['split'],
                           method=r['method'], seed=r['seed'], lam=r['lam'], snapshot=i, event=m['event'],
                           round=m['round'], cls=k, n_total=int(np.sum(lab == k)), n_pseudo=int(sel.sum()),
                           purity_pseudo=float(np.mean(gt[sel] == k)) * 100 if sel.any() else float('nan'))
                for code, name in ((1, 'init'), (2, 'cou')):
                    s2 = (st == code) & (lab == k)
                    row[f'n_{name}'] = int(s2.sum())
                    row[f'purity_{name}'] = float(np.mean(gt[s2] == k)) * 100 if s2.any() else float('nan')
                dyn.append(row)
        pred_path = r['out_dir'] / 'full_inference_map.npy'
        if pred_path.exists():
            mask, y = test_labels(r['dataset'], r['split'])
            pred = np.load(pred_path)[mask]
            for k in range(1, K + 1):
                acc_rows.append(dict(tag=r['tag'], group=r['group'], dataset=r['dataset'], split=r['split'],
                                     method=r['method'], seed=r['seed'], lam=r['lam'], cls=k,
                                     n_test=int(np.sum(y == k)),
                                     acc=float(np.mean(pred[y == k] == k)) * 100 if np.any(y == k) else float('nan')))
            r['OA_map'] = float(np.mean(pred == y)) * 100
    write_csv(OUT / 'g1_pool_dynamics.csv', dyn)
    write_csv(OUT / 'g1_class_accuracy.csv', acc_rows)

    # contested (multi-claimed) pixels in the pool at the start and at the end of CPST (R1-2)
    cont_rows = []
    for r in runs:
        if r['group'] != 'g1':
            continue
        K = len(class_names(r['dataset']))
        mask, _ = test_labels(r['dataset'], r['split'])
        W = mask.shape[1]
        contested = contested_ids(r['cache'])
        snaps = {m['event']: (lab, st, gt) for i, m, lab, st, gt in snapshots(r['pool_log'])
                 if m['event'] in ('init', 'final')}
        z = np.load(r['pool_log'])
        meta = json.loads(str(z['meta']))['snapshots']
        o = z['offsets']
        idx = {m['event']: i for i, m in enumerate(meta) if m['event'] in ('init', 'final')}
        pix = {e: z['coords'][o[i]:o[i + 1], 0].astype(np.int64) * W + z['coords'][o[i]:o[i + 1], 1]
               for e, i in idx.items()}
        lab0, st0, _ = snaps['init']
        labF, stF, gtF = snaps['final']
        n0 = len(lab0)
        is_c0 = np.isin(pix['init'], contested) & (st0 == 1)
        is_cF = np.isin(pix['final'], contested) & (stF != 0)
        relabel = np.zeros(len(labF), bool)
        relabel[:n0] = labF[:n0] != lab0   # pool entries keep their index; COU only appends
        for k in range(1, K + 1):
            s0 = is_c0 & (lab0 == k)
            sF = is_cF & (labF == k)
            cont_rows.append(dict(dataset=r['dataset'], split=r['split'], seed=r['seed'], method=r['method'], cls=k,
                                  init_n=int(s0.sum()),
                                  init_purity=float(np.mean(snaps['init'][2][s0] == k)) * 100 if s0.any() else float('nan'),
                                  final_n=int(sF.sum()),
                                  final_purity=float(np.mean(gtF[sF] == k)) * 100 if sF.any() else float('nan'),
                                  final_from_expansion=int((sF & (stF == 2)).sum()),
                                  relabelled_into=int((sF & relabel).sum()),
                                  relabelled_out=int((is_c0 & (lab0 == k) & (labF[:n0] != k)).sum())))
    write_csv(OUT / 'g1_contested_pixels.csv', cont_rows)

    # ------------------------------------------------------------------ reproduction check
    P('## Reproduction check (same command as the archived follow-up-runner runs)\n')
    P('OA of the new run minus the archived run with identical command, cache and seed. Training is '
      'not bit-wise deterministic (identical pools previously differed by up to 8.28 pp).\n')
    P('| Dataset | method | seed | n | mean diff (pp) | max abs diff | new mean OA | archived mean OA |')
    P('|---|---|---|---|---|---|---|---|')
    for ds in ('MUUFL', 'Trento'):
        for meth in ('independent', 'pre_admission_competitive'):
            for seed in (2026, 1337, 3407):
                pairs = []
                for r in runs:
                    if (r['group'], r['dataset'], r['method'], r['seed']) != ('g1', ds, meth, seed):
                        continue
                    tag = f'{ds.lower()}_s{r["split"]}_r100_{meth}' + ('' if seed == 2026 else f'_m{seed}')
                    p = ROOT / 'study_2027' / 'results' / 'experiments' / tag / ds / 'summary.json'
                    if p.exists():
                        pairs.append((r['OA'], 100 * json.loads(p.read_text(encoding='utf-8'))['oa']))
                if pairs:
                    d = np.array([x - y for x, y in pairs])
                    P(f'| {ds} | {meth} | {seed} | {len(d)} | {d.mean():+.2f} | {np.abs(d).max():.2f} | '
                      f'{np.mean([x for x, _ in pairs]):.2f} | {np.mean([y for _, y in pairs]):.2f} |')
    mism = [r for r in runs if 'OA_map' in r and abs(r['OA_map'] - r['OA']) > 0.05]
    P(f'\nOA recomputed from full_inference_map.npy differs from summary.json by >0.05 pp in {len(mism)} run(s).\n')

    # ------------------------------------------------------------------ G1 class distribution
    g1 = [r for r in runs if r['group'] == 'g1']
    if g1:
        P('## G1: OA, competitive minus independent (seeds averaged within split)\n')
        P('| Dataset | seeds | indep OA | comp OA | diff [95% CI over splits] | splits won |')
        P('|---|---|---|---|---|---|')
        for ds in ('MUUFL', 'Trento'):
            rs = [r for r in g1 if r['dataset'] == ds]
            if not rs:
                continue
            sm = per_split_mean(rs, lambda r: (r['method'], r['split']), 'OA')
            sp = sorted({s for (m, s) in sm if m == 'independent'} & {s for (m, s) in sm if m == 'pre_admission_competitive'})
            d = [sm[('pre_admission_competitive', s)] - sm[('independent', s)] for s in sp]
            seeds = sorted({r['seed'] for r in rs})
            P(f'| {ds} | {",".join(map(str, seeds))} | {np.mean([sm[("independent", s)] for s in sp]):.2f} | '
              f'{np.mean([sm[("pre_admission_competitive", s)] for s in sp]):.2f} | {fmt(tci(d))} | {sum(x > 0 for x in d)}/{len(d)} |')

        P('\n## G1: class distribution of the pool before (initial) and after (end of CPST) training\n')
        P('Means over splits (seeds averaged). share = class fraction of the pseudo-labelled pool; '
          'imbalance = max/min class count; H = normalised entropy of the class distribution.\n')
        P('| Dataset | method | stage | pseudo-labels | purity % | imbalance max/min | H | empty classes |')
        P('|---|---|---|---|---|---|---|---|')
        stage_stats = defaultdict(list)
        for r in g1:
            K = len(class_names(r['dataset']))
            rows = [x for x in dyn if x['tag'] == r['tag']]
            for stage in ('init', 'final'):
                snap = [x for x in rows if x['event'] == stage]
                cnt = np.array([x['n_pseudo'] for x in sorted(snap, key=lambda x: x['cls'])], float)
                pur_num = sum(x['n_pseudo'] * x['purity_pseudo'] / 100 for x in snap if x['n_pseudo'])
                pos = cnt[cnt > 0]
                p = pos / pos.sum() if pos.sum() else pos
                stage_stats[(r['dataset'], r['method'], stage, r['split'])].append(dict(
                    n=cnt.sum(), purity=100 * pur_num / max(cnt.sum(), 1),
                    imb=pos.max() / pos.min() if len(pos) else np.nan,
                    H=float(-(p * np.log(p)).sum() / np.log(K)) if len(pos) else 0.0, empty=int((cnt == 0).sum())))
        for ds in ('MUUFL', 'Trento'):
            for meth in ('independent', 'pre_admission_competitive'):
                for stage in ('init', 'final'):
                    keys = [k for k in stage_stats if k[:3] == (ds, meth, stage)]
                    if not keys:
                        continue
                    agg = {f: np.mean([np.mean([v[f] for v in stage_stats[k]]) for k in keys])
                           for f in ('n', 'purity', 'imb', 'H', 'empty')}
                    P(f'| {ds} | {meth} | {stage} | {agg["n"]:.0f} | {agg["purity"]:.1f} | {agg["imb"]:.1f} | '
                      f'{agg["H"]:.3f} | {agg["empty"]:.1f} |')

        P('\n## G1: contested pixels (claimed by two or more classes) held by each class, before and after training\n')
        P('Means per run. init = contested pixels among the initial pseudo-labels; final = contested pixels in the '
          'pool at the end of CPST (initial ones after refinement plus those added by expansion); '
          'relabelled in/out = initial contested pixels moved into/out of the class by refinement.\n')
        P('| Dataset | class | init n (I / C) | init purity (I / C) | final n (I / C) | final purity (I / C) | '
          'added by expansion (I / C) | relabelled in/out (I) | relabelled in/out (C) |')
        P('|---|---|---|---|---|---|---|---|---|')
        for ds in ('MUUFL', 'Trento'):
            rs = [x for x in cont_rows if x['dataset'] == ds]
            if not rs:
                continue
            names = class_names(ds)
            def cm(meth, k, f):
                v = [x[f] for x in rs if x['method'] == meth and x['cls'] == k and np.isfinite(x[f])]
                return float(np.mean(v)) if v else float('nan')
            I, C = 'independent', 'pre_admission_competitive'
            for k in range(1, len(names) + 1):
                P(f'| {ds} | {k} {names[k - 1]} | {cm(I, k, "init_n"):.0f} / {cm(C, k, "init_n"):.0f} | '
                  f'{cm(I, k, "init_purity"):.1f} / {cm(C, k, "init_purity"):.1f} | '
                  f'{cm(I, k, "final_n"):.0f} / {cm(C, k, "final_n"):.0f} | '
                  f'{cm(I, k, "final_purity"):.1f} / {cm(C, k, "final_purity"):.1f} | '
                  f'{cm(I, k, "final_from_expansion"):.0f} / {cm(C, k, "final_from_expansion"):.0f} | '
                  f'{cm(I, k, "relabelled_into"):.0f} / {cm(I, k, "relabelled_out"):.0f} | '
                  f'{cm(C, k, "relabelled_into"):.0f} / {cm(C, k, "relabelled_out"):.0f} |')
            for meth in (I, C):
                tot0 = np.mean([sum(x['init_n'] for x in rs if x['method'] == meth and x['split'] == sp and x['seed'] == sd)
                                for sp, sd in {(x['split'], x['seed']) for x in rs if x['method'] == meth}])
                totF = np.mean([sum(x['final_n'] for x in rs if x['method'] == meth and x['split'] == sp and x['seed'] == sd)
                                for sp, sd in {(x['split'], x['seed']) for x in rs if x['method'] == meth}])
                P(f'\n{ds} {meth}: contested pixels in the pool per run, init {tot0:.0f}, final {totF:.0f}.')

        # per-class before/after and accuracy change
        P('\n## G1: per class, initial and final pseudo-labels, purity, and test-accuracy change\n')
        P('Counts are means per run; dAcc = competitive minus independent test accuracy (pp), '
          'seeds averaged within split, 95% t-CI over splits.\n')
        P('| Dataset | class | init n (I / C) | init purity (I / C) | final n (I / C) | final purity (I / C) | '
          'added by expansion (I / C) | expansion purity (I / C) | dAcc |')
        P('|---|---|---|---|---|---|---|---|---|')
        summary_rows = []
        for ds in ('MUUFL', 'Trento'):
            names = class_names(ds)
            rs = [x for x in dyn if x['group'] == 'g1' and x['dataset'] == ds]
            if not rs:
                continue
            ar = [x for x in acc_rows if x['group'] == 'g1' and x['dataset'] == ds]
            for k in range(1, len(names) + 1):
                def mean(meth, stage, field):
                    v = [x[field] for x in rs if x['method'] == meth and x['event'] == stage and x['cls'] == k]
                    v = [x for x in v if np.isfinite(x)]
                    return float(np.mean(v)) if v else float('nan')
                sm = per_split_mean([x for x in ar if x['cls'] == k], lambda x: (x['method'], x['split']), 'acc')
                sp = sorted({s for (m, s) in sm if m == 'independent'} & {s for (m, s) in sm if m == 'pre_admission_competitive'})
                d = tci([sm[('pre_admission_competitive', s)] - sm[('independent', s)] for s in sp])
                I, C = 'independent', 'pre_admission_competitive'
                row = dict(dataset=ds, cls=k, name=names[k - 1],
                           init_n_I=mean(I, 'init', 'n_pseudo'), init_n_C=mean(C, 'init', 'n_pseudo'),
                           init_pur_I=mean(I, 'init', 'purity_pseudo'), init_pur_C=mean(C, 'init', 'purity_pseudo'),
                           final_n_I=mean(I, 'final', 'n_pseudo'), final_n_C=mean(C, 'final', 'n_pseudo'),
                           final_pur_I=mean(I, 'final', 'purity_pseudo'), final_pur_C=mean(C, 'final', 'purity_pseudo'),
                           cou_n_I=mean(I, 'final', 'n_cou'), cou_n_C=mean(C, 'final', 'n_cou'),
                           cou_pur_I=mean(I, 'final', 'purity_cou'), cou_pur_C=mean(C, 'final', 'purity_cou'),
                           dAcc=d[0], dAcc_lo=d[1], dAcc_hi=d[2])
                summary_rows.append(row)
                mark = ' **' if k in FOCUS[ds] else ''
                P(f'| {ds} | {k} {names[k - 1]}{mark} | {row["init_n_I"]:.0f} / {row["init_n_C"]:.0f} | '
                  f'{row["init_pur_I"]:.1f} / {row["init_pur_C"]:.1f} | {row["final_n_I"]:.0f} / {row["final_n_C"]:.0f} | '
                  f'{row["final_pur_I"]:.1f} / {row["final_pur_C"]:.1f} | {row["cou_n_I"]:.0f} / {row["cou_n_C"]:.0f} | '
                  f'{row["cou_pur_I"]:.1f} / {row["cou_pur_C"]:.1f} | {fmt(d)} |')
        write_csv(OUT / 'g1_classwise_summary.csv', summary_rows)
        for ds in ('MUUFL', 'Trento'):
            rr = [x for x in summary_rows if x['dataset'] == ds and np.isfinite(x['dAcc'])]
            if len(rr) >= 4:
                lr = [np.log((x['final_n_C'] + 1) / (x['final_n_I'] + 1)) for x in rr]
                dp = [x['final_pur_C'] - x['final_pur_I'] for x in rr]
                da = [x['dAcc'] for x in rr]
                r1 = stats.spearmanr(lr, da)
                ok = [i for i, v in enumerate(dp) if np.isfinite(v)]
                r2 = stats.spearmanr([dp[i] for i in ok], [da[i] for i in ok])
                P(f'\n{ds}: across classes, Spearman(log final-count ratio C/I, dAcc) = {r1.statistic:+.2f} '
                  f'(p={r1.pvalue:.2f}); Spearman(final purity change, dAcc) = {r2.statistic:+.2f} (p={r2.pvalue:.2f}); n={len(rr)} classes.')

        P('\n## G1: focus classes over CPST rounds (mean count / purity of pseudo-labels per run)\n')
        for ds, ks in FOCUS.items():
            rs = [x for x in dyn if x['group'] == 'g1' and x['dataset'] == ds]
            if not rs:
                continue
            names = class_names(ds)
            for k in ks:
                P(f'\n**{ds}: {names[k - 1]}**\n')
                P('| snapshot | event | round | independent n | independent purity | competitive n | competitive purity |')
                P('|---|---|---|---|---|---|---|')
                for i in sorted({x['snapshot'] for x in rs}):
                    sel = [x for x in rs if x['snapshot'] == i and x['cls'] == k]
                    if not sel:
                        continue
                    ev = sel[0]['event']
                    if ev == 'fiu':
                        continue  # FIU snapshots shown only through the next COU/final row
                    vals = []
                    for meth in ('independent', 'pre_admission_competitive'):
                        s2 = [x for x in sel if x['method'] == meth]
                        pv = [x['purity_pseudo'] for x in s2 if np.isfinite(x['purity_pseudo'])]
                        vals += [np.mean([x['n_pseudo'] for x in s2]) if s2 else float('nan'),
                                 np.mean(pv) if pv else float('nan')]
                    P(f'| {i} | {ev} | {sel[0]["round"]} | {vals[0]:.0f} | {vals[1]:.1f} | {vals[2]:.0f} | {vals[3]:.1f} |')

    # ------------------------------------------------------------------ G2 lambda sweep
    g2rows = []
    for r in runs:
        if r['group'] == 'g2' or (r['group'] == 'g1' and r['seed'] == 2026):
            init = [x for x in dyn if x['tag'] == r['tag'] and x['event'] == 'init']
            n = sum(x['n_init'] for x in init)
            pur = sum(x['n_init'] * x['purity_init'] / 100 for x in init if x['n_init']) / max(n, 1) * 100
            g2rows.append(dict(dataset=r['dataset'], split=r['split'], method=r['method'], lam=r['lam'],
                               source=r['group'], OA=r['OA'], AA=r['AA'], init_pool=n, init_purity=pur))
    write_csv(OUT / 'g2_lambda.csv', g2rows)
    if any(x['source'] == 'g2' for x in g2rows):
        P('\n## G2: lambda sensitivity (full PGPL, rho=10%, seed 2026; lambda=0.04 from G1)\n')
        P('| Dataset | lambda | init purity I / C | OA indep | OA comp | comp - indep [95% CI] | splits won |')
        P('|---|---|---|---|---|---|---|')
        sens = defaultdict(list)
        for ds in ('MUUFL', 'Trento'):
            for lam in sorted({x['lam'] for x in g2rows if x['dataset'] == ds}):
                rs = [x for x in g2rows if x['dataset'] == ds and x['lam'] == lam]
                I = {x['split']: x for x in rs if x['method'] == 'independent'}
                C = {x['split']: x for x in rs if x['method'] == 'pre_admission_competitive'}
                sp = sorted(set(I) & set(C))
                if not sp:
                    continue
                d = [C[s]['OA'] - I[s]['OA'] for s in sp]
                sens[(ds, 'independent')].append(np.mean([I[s]['OA'] for s in sp]))
                sens[(ds, 'pre_admission_competitive')].append(np.mean([C[s]['OA'] for s in sp]))
                sens[(ds, 'diff')].append(np.mean(d))
                P(f'| {ds} | {lam:g} | {np.mean([I[s]["init_purity"] for s in sp]):.1f} / {np.mean([C[s]["init_purity"] for s in sp]):.1f} | '
                  f'{np.mean([I[s]["OA"] for s in sp]):.2f} | {np.mean([C[s]["OA"] for s in sp]):.2f} | {fmt(tci(d))} | '
                  f'{sum(x > 0 for x in d)}/{len(d)} |')
        P('\nRange of the split-mean OA over the lambda grid (max - min):\n')
        for (ds, what), v in sens.items():
            if len(v) > 1:
                P(f'- {ds} {what}: {max(v) - min(v):.2f} pp over {len(v)} lambda values')
        # per-split spread
        for ds in ('MUUFL', 'Trento'):
            for meth in ('independent', 'pre_admission_competitive'):
                by_split = defaultdict(list)
                for x in g2rows:
                    if x['dataset'] == ds and x['method'] == meth:
                        by_split[x['split']].append(x['OA'])
                sds = [np.std(v, ddof=1) for v in by_split.values() if len(v) > 1]
                if sds:
                    P(f'- {ds} {meth}: mean within-split SD of OA across lambda {np.mean(sds):.2f} pp')
    (OUT / 'GPU_SUMMARY.md').parent.mkdir(parents=True, exist_ok=True)
    (OUT / ('GPU_SUMMARY_smoke.md' if a.smoke else 'GPU_SUMMARY.md')).write_text('\n'.join(md) + '\n', encoding='utf-8')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
