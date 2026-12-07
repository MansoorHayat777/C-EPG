"""R1.1 (sample-index tie rule): equal costs at the admission cut-off of competitive assignment.

An ownership tie is between the claimants of one instance, which share its pixel index, so a sample-index rule
cannot decide it; it applies only to the ranking within a class at admission. This script checks that ranking on the
archived candidate caches of the ten development splits (five MUUFL development splits, five Trento splits):

  ownership   : minimum cost, ties to the smaller class index (Eq. owner of the main text)
  admission   : the ceil(rho * |C'_k|) lowest-cost members of each owned set, rho in {0.05, 0.10}
  compared    : np.argsort of the costs (historical ranking) versus np.lexsort((pixel id, cost))
                (equal costs broken by pixel index)

Columns of results/admission_ties.csv:
  pool                     admitted instances (sum over classes)
  equal_cost_pairs_owned   adjacent equal costs inside the sorted owned sets (any position)
  equal_cost_pairs_admitted adjacent equal costs inside the admitted part
  ties_at_cutoff           classes whose last admitted and first rejected instance have equal cost
  changed_instances        instances admitted under one ranking but not the other (per ranking)
  equal_cost_pairs_owned_f32, ties_at_cutoff_f32   the same counts after casting the costs to float32

Read-only on study_2027/. Usage: python -I electronics_revision/scripts/admission_tie_check.py
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / 'study_2027' / 'results' / 'selector_only'
OUT = ROOT / 'electronics_revision' / 'results' / 'admission_ties.csv'
SPLITS = (42, 123, 2021, 3407, 9999)
RHOS = (0.05, 0.10)


def owners(path: Path):
    z = np.load(path)
    ids, cls, scr = z['candidate_ids'], z['candidate_class_ids'], z['reliability_scores']
    o = np.lexsort((cls, scr, ids))          # per instance: lowest cost first, ties to the smaller class index
    ids_o, cls_o, scr_o = ids[o], cls[o], scr[o]
    first = np.r_[True, ids_o[1:] != ids_o[:-1]]
    return ids_o[first], cls_o[first], scr_o[first]


CONFIRMATION = ROOT / 'study_2027' / 'results' / 'extensions' / 'confirmation' / 'selector_only' / 'MUUFL'
CONFIRMATION_SPLITS = (31415, 27182, 16180, 57721, 86753)


def caches():
    for ds in ('MUUFL', 'Trento'):
        for sp in SPLITS:
            yield 'development' if ds == 'MUUFL' else 'main', ds, sp, CACHE / ds / f'split_{sp}' / 'rho_0.100' / 'candidate_scores.npz'
    for sp in CONFIRMATION_SPLITS:
        yield 'confirmation', 'MUUFL', sp, CONFIRMATION / f'split_{sp}' / 'rho_0.100' / 'candidate_scores.npz'


def main() -> None:
    rows = []
    for proto, ds, sp, path in caches():
            oid, ocl, osc = owners(path)
            for rho in RHOS:
                r = dict(protocol=proto, dataset=ds, split=sp, rho=rho, pool=0, equal_cost_pairs_owned=0, equal_cost_pairs_admitted=0,
                         ties_at_cutoff=0, changed_instances=0, equal_cost_pairs_owned_f32=0, ties_at_cutoff_f32=0)
                for k in np.unique(ocl):
                    m = ocl == k
                    kid, ksc = oid[m], osc[m]
                    pix = np.argsort(kid, kind='stable')
                    kid, ksc = kid[pix], ksc[pix]
                    n = len(kid)
                    q = min(n, max(1, math.ceil(rho * n)))
                    a = np.argsort(ksc)                    # historical ranking
                    b = np.lexsort((kid, ksc))             # equal costs broken by pixel index
                    sa, sb = set(kid[a[:q]].tolist()), set(kid[b[:q]].tolist())
                    r['changed_instances'] += len(sa ^ sb) // 2
                    r['pool'] += q
                    s = np.sort(ksc)
                    r['equal_cost_pairs_owned'] += int(np.sum(s[1:] == s[:-1]))
                    r['equal_cost_pairs_admitted'] += int(np.sum(s[1:q] == s[:q - 1])) if q > 1 else 0
                    r['ties_at_cutoff'] += int(q < n and s[q - 1] == s[q])
                    s32 = np.sort(ksc.astype(np.float32))
                    r['equal_cost_pairs_owned_f32'] += int(np.sum(s32[1:] == s32[:-1]))
                    r['ties_at_cutoff_f32'] += int(q < n and s32[q - 1] == s32[q])
                rows.append(r)
    with OUT.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for proto, ds in (('development', 'MUUFL'), ('confirmation', 'MUUFL'), ('main', 'Trento')):
        for rho in RHOS:
            sel = [r for r in rows if r['protocol'] == proto and r['dataset'] == ds and r['rho'] == rho]
            tot = {k: sum(r[k] for r in sel) for k in rows[0] if k not in ('protocol', 'dataset', 'split', 'rho')}
            print(proto, ds, rho, tot)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
