"""Read-only audit of two historical MUUFL pool-identity mismatches.
Does not patch training code or silently declare historical results repaired.
"""
import json, hashlib, re, sys
from pathlib import Path

ROOT=Path.cwd()
OUT=ROOT/'study_2027'/'final_checks'/'pool_audit'
OUT.mkdir(parents=True,exist_ok=True)
trace=ROOT/'study_2027'/'reports'/'POOL_IDENTITY_TRACE.md'
rows=[]
for name,rho,split,expected in [('MUUFL',0.10,123,'muufl_inductive_v1_pgpl_baseline'),('MUUFL',0.05,2021,'muufl_inductive_v1_epg_topk_005')]:
    d={'dataset':name,'rho':rho,'split':split,'historical_experiment':expected,
       'reconciliation_status':'unresolved until run and cache selected IDs are shown identical under a single fixed precision/tie rule'}
    rows.append(d)

if trace.exists():
    content=trace.read_text(encoding='utf-8',errors='replace')
    (OUT/'saved_pool_identity_trace.md').write_text(content,encoding='utf-8')
    rows[0]['historical_difference']='run 3644 vs cache 3643; one missing sample and one relabeled shared pixel'
    rows[1]['historical_difference']='run 1965 vs cache 1965; one swap near admission cutoff'
    rows[0]['historical_boundary_cost_margin']='6.333e-08'
    rows[1]['historical_boundary_cost_margin']='6.706e-08'
else:
    for r in rows:r['warning']='POOL_IDENTITY_TRACE.md not present in current repository'

# Inventory candidate/run selection artifacts, without modifying anything.
search_roots=[ROOT/'study_2027'/'results',ROOT/'study_2027'/'tables',ROOT/'results']
artifacts=[]
for sub in search_roots:
    if not sub.exists():continue
    for p in sub.rglob('*'):
        if not p.is_file():continue
        if p.name in ('epg_selection_mask.npy','epg_labels.npy','independent_selection.npz'):
            st=p.stat()
            artifacts.append({'path':str(p.relative_to(ROOT)),'bytes':st.st_size,'mtime_ns':st.st_mtime_ns})

# Inspect actual matching pool files when possible, without guessing cache schemas.
try:
    import numpy as np
    matching=[]
    for item in artifacts:
        rel=item['path'].lower()
        if any(tag in rel for tag in ['split123','s123','split2021','s2021']):
            matching.append(item)
    for item in matching[:300]:
        p=ROOT/item['path']
        try:
            a=np.load(p,allow_pickle=False,mmap_mode='r' if p.suffix=='.npy' else None)
            if p.suffix=='.npz':
                item['array_members']={k:{'shape':list(a[k].shape),'dtype':str(a[k].dtype)} for k in a.files}
                a.close()
            else:
                item['shape']=list(a.shape)
                item['dtype']=str(a.dtype)
        except Exception as e:item['read_error']=str(e)
except ImportError:pass

report={'cases':rows,'matching_selection_artifacts':[x for x in artifacts if any(t in x['path'].lower() for t in ['s123','split123','s2021','split2021'])],
'found_selection_files':len(artifacts),
'important':'A near-cutoff FP difference is an explanation, not a proof that saved pools match. Do not silently replace previously trained results. Re-run both cases using the same frozen float64 normalization, score precision, deterministic (cost,pixel_id) ordering and compare exact IDs/labels before declaring resolved.',
'recommended_invariant':'Every trained arm should retain a cryptographic hash of its actual selected (pixel_id,class_id) pairs and of its cached candidates.'}
(OUT/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
lines=['# MUUFL pool identity verification','',f'Saved trace available: {trace.exists()}',f'Selection artifact files located: {len(artifacts)}','']
for d in rows:
    lines+= [f"## {d['dataset']} rho={d['rho']} split={d['split']}", d.get('historical_difference','Historical comparison unavailable.'),f"Status: **{d['reconciliation_status']}**",'']
lines+=['## Next action','Before asserting exact reproducibility, reconstruct both affected selectors with one fixed normalization and deterministic float64 score-then-ID tie rule, and compare exact selected IDs and labels. This audit intentionally does not overwrite historical outputs.','']
(OUT/'POOL_AUDIT.md').write_text('\n'.join(lines),encoding='utf-8')
print('\n'.join(lines))
