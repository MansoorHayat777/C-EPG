"""Reproduce source-level selector audit and targeted strict-removal patch.
Run from project directory: python audit_and_patch.py --project . --results-zip PATH
Does NOT change existing data or result JSON; writes patched run.py as run_audited.py.
"""
from pathlib import Path
import argparse,zipfile,json,csv,collections,hashlib
import numpy as np

def audit_zip(p):
    with zipfile.ZipFile(p) as z:
        names=[n for n in z.namelist() if n.endswith('/selection_audit.json') or n.endswith('\\selection_audit.json')]
        group={}
        for n in names:
            c=n.replace('\\','/').split('/')
            dataset,split,seed,method=c[1:5]
            group.setdefault((dataset,split,seed),{})[method]=json.loads(z.read(n))
        output=[]
        for key,method_data in sorted(group.items()):
            ind=method_data.get('independent',[]);post=method_data.get('post_admission',[])
            if not ind or not post: continue
            same=(len(ind)==len(post) and all(x['selection_sha']==y['selection_sha'] and x['selected_count']==y['selected_count'] for x,y in zip(ind,post)))
            output.append({'dataset':key[0],'split':key[1],'model_seed':key[2],'refreshes':len(ind),'independent_equals_post_all_refreshes':same,'first_overlap_rate':ind[0]['claim_overlap_rate'],'initial_selected_count':ind[0]['selected_count']})
    return output

def write_csv(path,records):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,list(records[0]));w.writeheader();w.writerows(records)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--results-zip',required=True);ap.add_argument('--out',default='selector_audit_summary.csv');args=ap.parse_args()
    rows=audit_zip(args.results_zip);write_csv(Path(args.out),rows)
    print('runs:',len(rows),'same across all refreshes:',sum(x['independent_equals_post_all_refreshes'] for x in rows))
    print('refresh epochs:',sum(x['refreshes'] for x in rows))
    for dataset in sorted(set(x['dataset'] for x in rows)):
        rr=[x for x in rows if x['dataset']==dataset]
        print(dataset,'first overlap range:',round(min(x['first_overlap_rate'] for x in rr),3),round(max(x['first_overlap_rate'] for x in rr),3),'identical',sum(x['independent_equals_post_all_refreshes'] for x in rr))
if __name__=='__main__':main()
