"""Paired split-level analysis. Model-seed replicates averaged within split."""
from pathlib import Path
import json,csv,collections,math,sys
import numpy as np
from scipy.stats import t
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('study_2027/cross_modal/results')
rows=[]
for f in root.glob('*/split_*/**/metrics.json'):
    rows.append(json.loads(f.read_text(encoding='utf8')))
if not rows:
    print('No completed metrics found.');sys.exit(0)
datasets=sorted({r['dataset'] for r in rows});summary=[]
for name in datasets:
    rr=[r for r in rows if r['dataset']==name]
    methods=sorted({r['method'] for r in rr})
    for method in methods:
        vals=np.array([r['OA'] for r in rr if r['method']==method])
        summary.append({'dataset':name,'method':method,'n_completed':len(vals),'mean_OA':round(float(vals.mean()),4),'sd_run_OA':round(float(vals.std(ddof=1)),4) if len(vals)>1 else None})
    proposed={(r['split'],r['model_seed']):r['OA'] for r in rr if r['method']=='competitive'}
    for other in methods:
        if other=='competitive':continue
        comps={(r['split'],r['model_seed']):r['OA'] for r in rr if r['method']==other}
        shared=sorted(set(proposed)&set(comps))
        bysplit=collections.defaultdict(list)
        for key in shared:bysplit[key[0]].append(proposed[key]-comps[key])
        diffs=np.asarray([np.mean(v) for _,v in sorted(bysplit.items())])
        if len(diffs)>1:
            lo,hi=t.interval(.95,len(diffs)-1,loc=float(diffs.mean()),scale=float(diffs.std(ddof=1)/np.sqrt(len(diffs))))
        else:lo=hi=float('nan')
        summary.append({'dataset':name,'comparison':f'competitive minus {other}','n_split_pairs':len(diffs),'n_run_pairs':len(shared),'mean_paired_OA_pp':round(float(diffs.mean()),4) if len(diffs) else None,'CI95_split_level':[round(float(lo),4),round(float(hi),4)],'positive_splits':int((diffs>0).sum())})
out=root/'analysis.json';out.write_text(json.dumps(summary,indent=2),encoding='utf8')
for row in summary:print(row)
print('Saved:',out)
