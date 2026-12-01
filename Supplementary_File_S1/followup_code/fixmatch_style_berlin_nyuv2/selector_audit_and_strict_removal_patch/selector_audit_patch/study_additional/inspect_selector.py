"""Nontraining audit of actual model checkpoints and real-data admission collisions.

Run from the project root with python -m study_additional.inspect_selector --project .
Does NOT modify existing training runs, checkpoints, or results.
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
from . import run as R

def build_args():
    p=argparse.ArgumentParser(description='Audit whether independently admitted lists actually collide')
    p.add_argument('--project',default='.')
    p.add_argument('--dataset',default='both',choices=('both','BerlinHSISAR','NYUv2_RGBD'))
    p.add_argument('--splits',nargs='+',type=int,default=list(R.SPLITS))
    p.add_argument('--model-seeds',nargs='+',type=int,default=list(R.SEEDS))
    p.add_argument('--shots',type=int,default=5)
    p.add_argument('--candidates',type=int,default=30000)
    p.add_argument('--eval-pixels',type=int,default=8000)
    p.add_argument('--nyu-grid',type=int,default=18)
    p.add_argument('--nyu-classes',type=int,default=8)
    p.add_argument('--claim-quantile',type=float,default=.68)
    p.add_argument('--prob-floor',type=float,default=.025)
    p.add_argument('--min-claims',type=int,default=100)
    p.add_argument('--rho',type=float,default=.1)
    p.add_argument('--fixmatch-threshold',type=float,default=.85)
    p.add_argument('--cpu',action='store_true')
    return p.parse_args()

def diagnostic(prob, pixel_ids, a):
    N,K=prob.shape
    qs=np.quantile(prob,a.claim_quantile,axis=0)
    elig=(prob>=qs[None,:]) & (prob>=a.prob_floor)
    scores=-np.log(np.maximum(prob,1.e-7))
    for k in range(K):
        if elig[:,k].sum()<a.min_claims:
            order=np.lexsort((pixel_ids,-prob[:,k]))
            elig[order[:min(N,a.min_claims)],k]=True
    claims=elig.sum(axis=1)
    admitted=np.zeros((N,K),dtype=bool)
    for k in range(K):
        indices=np.flatnonzero(elig[:,k])
        sorted_ids=indices[np.lexsort((pixel_ids[indices],scores[indices,k]))]
        admitted[sorted_ids[:int(np.ceil(a.rho*len(indices)))],k]=True
    adm_count=admitted.sum(1)
    coll=np.flatnonzero(adm_count>1)
    independent=np.full(N,-1,dtype=np.int16)
    for k in range(K):independent[admitted[:,k]]=k
    post=np.full(N,-1,dtype=np.int16)
    keep=np.flatnonzero(adm_count>0)
    post[keep]=np.argmin(np.where(admitted[keep],scores[keep],np.inf),axis=1)
    return {'n_candidates':N,'claim_overlap_n':int(np.sum(claims>1)),
            'claim_overlap_rate':float(np.sum(claims>1)/max(1,np.sum(claims>0))),
            'admission_collision_n':len(coll),
            'admission_collision_rate_of_admitted':float(len(coll)/max(1,len(keep))),
            'n_admitted_unique':len(keep),
            'n_instances_with_different_independent_post_labels':int(np.sum(independent!=post)),
            'independent_sha':R.sh(np.column_stack((pixel_ids[keep],independent[keep]))),
            'post_admission_sha':R.sh(np.column_stack((pixel_ids[keep],post[keep])))}

def main():
    import torch
    a=build_args();project=Path(a.project).resolve()
    out=project/'study_2027'/'remaining_experiments'/'selector_audit'
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name in (['BerlinHSISAR','NYUv2_RGBD'] if a.dataset=='both' else [a.dataset]):
        data=R.load_berlin(project,a) if name=='BerlinHSISAR' else R.load_nyu(project,a)
        for split in a.splits:
            arrays,labels,ids,meta=R.build_split(project,name,data,a,split)
            for seed in a.model_seeds:
                ck_path=project/'study_2027'/'remaining_experiments'/'warmup'/name/f'split_{split}'/f'model_{seed}.pt'
                if not ck_path.exists():raise FileNotFoundError('Missing saved warmup: '+str(ck_path))
                ck=torch.load(ck_path,map_location='cpu',weights_only=True)
                dev='cpu' if a.cpu or not torch.cuda.is_available() else 'cuda'
                net=R.make_net(ck['features'],ck['classes']).to(dev);net.load_state_dict(ck['state_dict'])
                prob=R.infer(net,arrays['candidate'],dev)
                x=diagnostic(prob,ids['candidate'],a)
                pools,diag=R.select_claims(prob,ids['candidate'],a)
                x.update({'dataset':name,'split':split,'model_seed':seed,
                    'independent_hash_matches_selector':x['independent_sha']==diag['pool_counts']['independent']['sha256'],
                    'post_hash_matches_selector':x['post_admission_sha']==diag['pool_counts']['post_admission']['sha256']})
                recorded=project/'study_2027'/'remaining_experiments'/'results'/name/f'split_{split}'/f'model_{seed}'/'independent'/'selection_audit.json'
                if recorded.exists():
                    audits=json.loads(recorded.read_text());x['matches_recorded_epoch0_hash']=x['independent_sha']==audits[0]['selection_sha']
                else:x['matches_recorded_epoch0_hash']=None
                rows.append(x)
                print(name,split,seed,'claim overlap',x['claim_overlap_n'],'admission collisions',x['admission_collision_n'], 'independent/post changed',x['n_instances_with_different_independent_post_labels'], 'replayed',x['matches_recorded_epoch0_hash'],flush=True)
    with (out/'epoch0_admission_collision_audit.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/'summary.json').write_text(json.dumps({'n_checkpoints':len(rows),'n_admission_collisions':sum(r['admission_collision_n'] for r in rows),'n_label_differences':sum(r['n_instances_with_different_independent_post_labels'] for r in rows),'all_recorded_replayed':all(r['matches_recorded_epoch0_hash'] is True for r in rows)},indent=2))
    print('WROTE:',out)
if __name__=='__main__':main()
