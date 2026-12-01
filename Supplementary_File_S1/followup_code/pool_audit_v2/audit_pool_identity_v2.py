"""Read-only, precision-aware audit of two MUUFL historical pool discrepancies.
Does not alter historical outputs, run training, or rewrite selector rankings.
Run from PGPL repository root with Python and NumPy available.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
import numpy as np

CASES = [
    dict(tag='MUUFL_rho010_s123', run='muufl_inductive_v1_pgpl_baseline', split=123, rho=.10),
    dict(tag='MUUFL_rho005_s2021', run='muufl_inductive_v1_epg_topk_005', split=2021, rho=.05),
]

def digest(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.view(np.uint8))
    return h.hexdigest()

def deterministic_rank(ids, scores):
    """Float64 score, then stable ascending pixel ID. Does not quantize scores."""
    ids = np.asarray(ids, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if len(ids) != len(scores) or not np.all(np.isfinite(scores)):
        raise ValueError('Mismatched lengths or non-finite scores')
    return np.lexsort((ids, scores))

def selftest():
    ids = np.array([9,2,5,1]); scores = np.array([.2,.2,.1,.2])
    assert list(ids[deterministic_rank(ids,scores)]) == [5,1,2,9]
    assert list(ids[deterministic_rank(ids,scores.astype('float32'))]) == [5,1,2,9]
    return True

def find_run_files(root, identifier):
    base = root/'study_2027'/'results'/'experiments'/identifier
    if not base.exists():
        return None, 'Run experiment directory unavailable: ' + str(base)
    pairs=[]
    for mask in base.rglob('epg_selection_mask.npy'):
        lab=mask.with_name('epg_labels.npy')
        if lab.exists(): pairs.append((mask,lab))
    if len(pairs)!=1:
        return None, f'Expected 1 mask and label pair, found {len(pairs)} in {base}'
    return pairs[0], None

def scan_caches(root, max_items=120):
    paths=[]
    for parent in (root/'study_2027', root/'results', root/'cache'):
        if not parent.exists(): continue
        for pattern in ('independent_selection.npz','*candidate*cache*.npz'):
            for p in parent.rglob(pattern):
                if p not in paths: paths.append(p)
                if len(paths)>=max_items: return paths
    return paths

def npz_metadata(p):
    with np.load(p,allow_pickle=False) as z:
        return {k:{'shape':list(z[k].shape),'dtype':str(z[k].dtype)} for k in z.files}

def run_audit(root, out):
    out.mkdir(parents=True, exist_ok=True)
    assert selftest()
    report={ 'date_utc': datetime.now(timezone.utc).isoformat(),
      'scope':'Read-only audit; no training; no cached replay asserted',
      'ranking_rule':'np.lexsort((pixel_id_int64, score_float64)); no score rounding',
      'original_artifacts_mutated':False,
      'historical_discrepancies_from_prior_trace':[
          {'run':'muufl_inductive_v1_pgpl_baseline','run_pool':3644,'cached_pool':3643,'only_run':1,'only_cache':0,'shared_relabelled':1,'cutoff_margin':6.333e-8},
          {'run':'muufl_inductive_v1_epg_topk_005','run_pool':1965,'cached_pool':1965,'only_run':1,'only_cache':1,'shared_relabelled':0,'cutoff_margin':6.706e-8}
      ],'cases':[],'cache_candidates':[]}
    for c in CASES:
        record={k:v for k,v in c.items()}
        files,error=find_run_files(root,c['run'])
        if error:
            record['status']='HISTORICAL_OUTPUT_MISSING'; record['error']=error
        else:
            maskfile,labfile=files
            m=np.load(maskfile,mmap_mode='r',allow_pickle=False)
            lab=np.load(labfile,mmap_mode='r',allow_pickle=False)
            if m.shape!=lab.shape:raise ValueError('Mask and labels shape mismatch: '+str(maskfile))
            ids=np.flatnonzero(m.ravel())
            classes=np.asarray(lab.ravel()[ids],dtype=np.int64)
            record.update(status='RUN_POOL_EXTRACTED_CACHE_REPLAY_PENDING',selected_n=len(ids),
               run_mask=str(maskfile.relative_to(root)),run_labels=str(labfile.relative_to(root)),
               shape=list(m.shape),class_counts={str(x):int((classes==x).sum()) for x in np.unique(classes)},
               ids_sha256=digest(ids),labels_sha256=digest(classes),selected_id_examples=ids[:12].tolist())
            np.savez_compressed(out/(c['tag']+'_historical_ids_labels.npz'),selected_ids=ids,selected_labels=classes)
        report['cases'].append(record)
    caches=scan_caches(root)
    for p in caches:
        try: info=npz_metadata(p)
        except Exception as e: info={'error':str(e)}
        report['cache_candidates'].append({'path':str(p.relative_to(root)), 'arrays':info})
    report['next_step']='Associate each original cached selector pool to the exact same dataset/split/rho and compare IDs and labels, then replay raw candidate generation with frozen normalization and precision. Do not infer cause solely from 6e-8 boundary margins.'
    (out/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    lines=['# Read-only MUUFL pool audit','',f'Examined repository: `{root}`','',
       'The canonical score ordering is float64 cost ascending, then pixel ID ascending.',
       'Historical results were preserved. This audit does not declare the discrepancies fixed.','']
    for c in report['cases']:
        lines += [f"## {c['tag']}",f"Status: **{c['status']}**",f"Historical run: `{c['run']}`",f"Saved run selections: {c.get('selected_n','not found')}",f"Source: `{c.get('run_mask','not found')}`",'']
    lines += ['## Cached selection files discovered',f'{len(caches)} candidate cache files inventoried. Their paths and array metadata appear in `audit.json`.','',
       '## Interpretation','Differences of approximately 6e-8 near the cutoff are consistent with normalization/precision sensitivity, but not proof. The original cache/run pairing and full numeric replay are needed.','',
       'Do not overwrite historical masks or retroactively update reported results. Use any fixed selector for new runs only, with a documented version.']
    (out/'POOL_AUDIT_V2.md').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines[:24]));print('\nSaved:',out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',default='.');p.add_argument('--out',default='study_2027/final_repro_novelty/pool_audit')
    a=p.parse_args();run_audit(Path(a.repo).resolve(),Path(a.out).resolve())
