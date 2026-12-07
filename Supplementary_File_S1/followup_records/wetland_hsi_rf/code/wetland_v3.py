"""HSI-only V3 causal controls and evaluation audit. Does not modify PGPL.

This is not a reproduction of the multimodal PGPL architecture. The control
comparison is a diagnostic experiment, not proof of independent mechanisms.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, time
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.stats import t as student_t
from scipy.ndimage import binary_dilation
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score

SCENES = {
    'ZY_YC_119': ('ZY_YC_data119.mat','ZY_YC_gt7.mat'),
    'ZY_YC_147': ('ZY_YC_data147.mat','ZY_YC_gt7.mat'),
    'GF_YC': ('GF_YC_data.mat','GF_YC_gt.mat'),
}
METHODS = ('support_only','independent','post_admission_min_score',
           'pre_admission_competitive','greedy_class_matched',
           'uncontested_first_matched','random_class_matched',
           'owner_random_rank_matched')

def load(path, key):
    d=loadmat(path,variable_names=[key])
    if key not in d: raise ValueError(f'Missing {key}: {path}')
    return np.asarray(d[key])

def tile_holdout(labels, h, w, classes, seed, tile, target_fraction, shots, buffer_pixels):
    """Choose spatial tiles as held-out regions; never fall back silently to pixel splits."""
    rng=np.random.default_rng(seed+99173)
    tr=(np.arange(h)//tile)[:,None]
    tc=(np.arange(w)//tile)[None,:]
    tw=math.ceil(w/tile)
    tilemap=np.broadcast_to(tr*tw+tc,(h,w)).ravel()
    labelled=np.flatnonzero(labels>0)
    n_tile=math.ceil(h/tile)*tw
    by_tile=np.zeros((n_tile,len(classes)),dtype=np.int32)
    for k,c in enumerate(classes):
        ix=np.flatnonzero(labels==c)
        by_tile[:,k]=np.bincount(tilemap[ix],minlength=n_tile)
    totals=by_tile.sum(axis=0)
    target=np.maximum(5,np.ceil(target_fraction*totals).astype(int))
    held=np.zeros(n_tile,dtype=bool)
    selected=by_tile[held].sum(axis=0)
    # Choose a small number of occupied tiles while preserving enough support per class.
    priority=rng.permutation(n_tile)
    # Prefer coverage of rare classes and avoid very large occupied tiles.
    for _ in range(n_tile):
        if np.all(selected>=target): break
        remaining=totals-selected
        needs=np.maximum(0,target-selected)
        eligible=np.flatnonzero((~held) & np.any(by_tile>0,axis=1))
        best=None; best_score=-np.inf
        for t in eligible:
            n=by_tile[t]
            if np.any(remaining-n < shots+2): continue
            benefit=np.sum(np.minimum(n,needs)/np.maximum(totals,1))
            if benefit<=0: continue
            overshoot=np.sum(np.maximum(n-needs,0)/np.maximum(totals,1))
            score=benefit-0.08*overshoot-1.e-8*int(np.where(priority==t)[0][0])
            if score>best_score: best_score=score;best=t
        if best is None: break
        held[best]=True
        selected+=by_tile[best]
    if not np.all(selected>=5):
        raise RuntimeError('Spatial holdout infeasible: cannot find at least five test pixels per class '
                           'without consuming available support. Try --tile 32; do not substitute pixel splits.')
    if not np.all(totals-selected>=shots):
        raise AssertionError('Spatial split left insufficient support')
    eval_mask=held[tilemap] & (labels>0)
    eval_idx=np.flatnonzero(eval_mask)
    # All pixels within holdout tiles are unavailable as candidates/support.
    excluded_tile=held[tilemap]
    blocked=excluded_tile.copy()
    if buffer_pixels>0:
        blocked=binary_dilation(excluded_tile.reshape(h,w),iterations=buffer_pixels).ravel()
    available_label_idx=np.flatnonzero((labels>0)&(~blocked))
    if any(np.sum(labels[available_label_idx]==c)<shots for c in classes):
        raise RuntimeError("Spatial buffer leaves insufficient class support. Use a smaller --buffer; never silently switch protocols.")
    return eval_idx, blocked, available_label_idx, dict(heldout_tiles=int(held.sum()),
                   total_tiles=int(n_tile),test_counts=selected.tolist(),tile_size=tile,buffer_pixels=buffer_pixels)

def support_choose(labels, ids, classes, seed, shots):
    rng=np.random.default_rng(seed)
    ret=[]
    for c in classes:
        cand=ids[labels[ids]==c]
        if len(cand)<shots: raise ValueError(f'Class {c}: only {len(cand)} support candidates')
        ret.extend(rng.choice(cand,size=shots,replace=False).tolist())
    return np.array(sorted(ret),dtype=np.int64)

def claims(C, S, support_y, classes, gate_fraction):
    proto=np.stack([S[support_y==c].mean(axis=0) for c in classes])
    costs=(1-np.clip(normalize(C)@normalize(proto).T,-1,1)).astype(np.float32)
    eligible=np.zeros(costs.shape,dtype=bool)
    size=max(1,math.ceil(len(C)*gate_fraction))
    for c in range(len(classes)):
        ix=np.argpartition(costs[:,c],size-1)[:size]
        eligible[ix,c]=True
    return costs,eligible

def make_pool(ix,yy,costs):
    ix=np.asarray(ix,dtype=np.int64);yy=np.asarray(yy,dtype=np.int32)
    if len(ix)!=len(yy): raise AssertionError('bad pool shape')
    score=costs[ix,yy].astype(np.float32)
    return (ix,yy,score)

def independent(costs,eligible,rho):
    ids=[];ys=[]
    for j in range(costs.shape[1]):
        avail=np.flatnonzero(eligible[:,j]);q=math.floor(rho*len(avail))
        chosen=avail[np.argsort(costs[avail,j],kind='stable')[:q]]
        ids.extend(chosen);ys.extend([j]*len(chosen))
    return make_pool(ids,ys,costs)

def dedup(p):
    ix,yy,ss=p
    order=np.lexsort((yy,ss,ix))
    a=ix[order];mask=np.r_[True,a[1:]!=a[:-1]] if len(a) else np.array([],dtype=bool)
    return (a[mask],yy[order][mask],ss[order][mask])

def pre(costs,eligible,rho):
    masked=np.where(eligible,costs,np.inf)
    owner=masked.argmin(axis=1)
    eligible_owner=np.isfinite(masked[np.arange(len(owner)),owner])
    owned_count=np.bincount(owner[eligible_owner],minlength=costs.shape[1])
    target=np.floor(rho*owned_count).astype(int)
    ids=[];ys=[]
    for j,q in enumerate(target):
        avail=np.flatnonzero(eligible_owner & (owner==j))
        chosen=avail[np.argsort(costs[avail,j],kind='stable')[:q]]
        ids.extend(chosen);ys.extend([j]*len(chosen))
    return make_pool(ids,ys,costs),target,owned_count,owner,eligible_owner

def matched(costs, eligible, quotas, mode, seed, owner=None, valid_owner=None):
    rng=np.random.default_rng(seed)
    used=np.zeros(len(costs),dtype=bool)
    claim_count=eligible.sum(axis=1)
    ids=[];ys=[]
    # Class order decided by observable candidate capacity only, never GT performance.
    order=sorted(range(len(quotas)),key=lambda j:(int(eligible[:,j].sum()),j))
    for j in order:
        cand=np.flatnonzero(eligible[:,j] & ~used)
        if len(cand)<quotas[j]:
            return None, f'infeasible {mode}: class {j} available={len(cand)} requested={quotas[j]}'
        if mode=='greedy_class_matched':
            ranked=cand[np.argsort(costs[cand,j],kind='stable')]
        elif mode=='uncontested_first_matched':
            ranked=cand[np.lexsort((cand,costs[cand,j],(claim_count[cand]>1).astype(int)))]
        elif mode=='random_class_matched':
            ranked=rng.permutation(cand)
        elif mode=='owner_random_rank_matched':
            if owner is None: raise ValueError('Owner required')
            # Draw ONLY from independently owned eligible set. Exact class targets,
            # but random ranking changes pixel identity without altering ownership.
            owned=cand[(owner[cand]==j)&valid_owner[cand]]
            if len(owned)<quotas[j]: return None, f'infeasible owner random for class {j}'
            ranked=rng.permutation(owned)
        else: raise ValueError(mode)
        take=ranked[:int(quotas[j])]
        used[take]=True
        ids.extend(take.tolist());ys.extend([j]*len(take))
    p=make_pool(ids,ys,costs)
    counts=np.bincount(p[1],minlength=len(quotas))
    if not np.array_equal(counts,quotas): raise AssertionError(f'{mode}: counts mismatch')
    if len(p[0])!=len(np.unique(p[0])): raise AssertionError(f'{mode}: duplicates')
    return p,None

def signature(p,candidate_ids):
    return set(zip(map(int,candidate_ids[p[0]]),map(int,p[1])))

def eval_model(train_x,train_y,test_x,test_y,seed,trees):
    model=RandomForestClassifier(n_estimators=trees,n_jobs=2,random_state=seed,
            min_samples_leaf=2,class_weight='balanced_subsample',max_features='sqrt')
    model.fit(train_x,train_y)
    yhat=model.predict(test_x)
    return (100*accuracy_score(test_y,yhat),100*balanced_accuracy_score(test_y,yhat))

def atomic_csv(path,rows):
    if not rows:return
    temp=path.with_suffix('.tmp')
    with temp.open('w',newline='',encoding='utf-8') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    temp.replace(path)

def paired_summary(rows,methods):
    out={}
    seeds=sorted(set(r['split'] for r in rows))
    for m in methods:
        mr=[r for r in rows if r['method']==m]
        if not mr: continue
        out[m]={ 'mean_OA':round(float(np.mean([x['OA'] for x in mr])),4),
                 'mean_AA':round(float(np.mean([x['AA'] for x in mr])),4),
                 'n_model_runs':len(mr)}
    contrasts={}
    for m in methods:
        if m=='pre_admission_competitive':continue
        diffs=[]
        for split in seeds:
            pp=[r['OA'] for r in rows if r['split']==split and r['method']=='pre_admission_competitive']
            bb=[r['OA'] for r in rows if r['split']==split and r['method']==m]
            if pp and bb: diffs.append(float(np.mean(pp)-np.mean(bb)))
        if not diffs:continue
        d=np.asarray(diffs)
        se=float(np.std(d,ddof=1)/np.sqrt(len(d))) if len(d)>1 else None
        ci=[float(np.mean(d)-student_t.ppf(.975,len(d)-1)*se),
            float(np.mean(d)+student_t.ppf(.975,len(d)-1)*se)] if se is not None else None
        contrasts[m]={'n_independent_splits':len(d),'mean_OA_difference':round(float(np.mean(d)),4),
                      'positive_splits':int(np.sum(d>0)),'paired_by_split':np.round(d,5).tolist(),
                      't_95_CI':np.round(ci,4).tolist() if ci is not None else None,
                      'interpretation':'Exploratory; split-level t interval, not independent spatial acquisitions'}
    return dict(means=out,paired_contrasts=contrasts)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data-root',default='data/_incoming/Wetland_Zenodo/extracted/wetland/dataset')
    p.add_argument('--out',required=True)
    p.add_argument('--scene',choices=SCENES,default='ZY_YC_119')
    p.add_argument('--protocol',choices=['pixel','spatial_tiles'],required=True)
    p.add_argument('--splits',default='42,123,2021,3407,9999')
    p.add_argument('--model-seeds',default='2026,1337,3407')
    p.add_argument('--shots',type=int,default=5)
    p.add_argument('--candidate-n',type=int,default=20000)
    p.add_argument('--gate',type=float,default=.20)
    p.add_argument('--rho',type=float,default=.10)
    p.add_argument('--pca',type=int,default=20)
    p.add_argument('--trees',type=int,default=120)
    p.add_argument('--tile',type=int,default=32)
    p.add_argument('--buffer',type=int,default=3)
    p.add_argument('--test-fraction',type=float,default=.20)
    args=p.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    if not 0<args.gate<=1 or not 0<args.rho<=1: raise ValueError('Gate/rho out of bounds')
    root=Path(args.data_root);dn,gn=SCENES[args.scene]
    print('Loading:',dn,gn,flush=True)
    cube=load(root/dn,'Data');gt=load(root/gn,'DataClass')
    if cube.ndim!=3 or cube.shape[:2]!=gt.shape:raise ValueError('Image/GT mismatch')
    h,w,b=cube.shape
    X=np.asarray(cube.reshape(-1,b),dtype=np.float32);del cube
    labels=np.asarray(gt.reshape(-1),dtype=np.int16);del gt
    valid=np.isfinite(X).all(axis=1)&(np.max(np.abs(X),axis=1)>0)
    cls=np.unique(labels[labels>0]);labelled=np.flatnonzero((labels>0)&valid)
    print('Shape',h,w,b,'classes',cls,'labelled',len(labelled),flush=True)
    splits=[int(v) for v in args.splits.split(',')];model_seeds=[int(v) for v in args.model_seeds.split(',')]
    rows=[];diagnostics=[]
    for si,seed in enumerate(splits):
        start=time.time();rng=np.random.default_rng(seed)
        if args.protocol=='pixel':
            available_label_idx=labelled
            support=support_choose(labels,available_label_idx,cls,seed,args.shots)
            eval_idx=np.setdiff1d(labelled,support)
            excluded=np.zeros(len(labels),dtype=bool);excluded[eval_idx]=True
            partition_meta={'evaluation':'All labelled non-support pixels',
                            'spatially_independent':False}
        else:
            eval_idx,excluded,available_label_idx,partition_meta=tile_holdout(
                labels,h,w,cls,seed,args.tile,args.test_fraction,args.shots,args.buffer)
            support=support_choose(labels,available_label_idx,cls,seed,args.shots)
            if np.intersect1d(support,eval_idx).size:raise AssertionError('Support leakage')
            partition_meta['evaluation']='Labels inside held-out spatial tiles'
            partition_meta['spatially_independent']=False # Same acquisition, nearby tiles still correlated.
        if not valid[support].all():raise ValueError('Invalid support spectrum')
        candidates=np.flatnonzero(valid & (~excluded))
        candidates=np.setdiff1d(candidates,support)
        candidate_idx=rng.choice(candidates,size=min(args.candidate_n,len(candidates)),replace=False)
        if np.intersect1d(candidate_idx,eval_idx).size:raise AssertionError('EVAL LEAK')
        if np.intersect1d(candidate_idx,support).size:raise AssertionError('SUPPORT LEAK')
        # PCA fit uses only support + permitted candidate features.
        fitidx=np.unique(np.r_[candidate_idx,support]);fit_x=X[fitidx]
        scaler=StandardScaler().fit(fit_x)
        fit_z=scaler.transform(fit_x)
        pca=PCA(n_components=min(args.pca,b,len(fitidx)-1),random_state=seed)
        pca.fit(fit_z)
        C=pca.transform(scaler.transform(X[candidate_idx])).astype(np.float32)
        S=pca.transform(scaler.transform(X[support])).astype(np.float32)
        E=pca.transform(scaler.transform(X[eval_idx])).astype(np.float32)
        costs,eligible=claims(C,S,labels[support],cls,args.gate)
        p_pre,quotas,owned_count,owner,valid_owner=pre(costs,eligible,args.rho)
        p_ind=independent(costs,eligible,args.rho)
        p_post=dedup(p_ind)
        pools={'support_only':make_pool([],[],costs),'independent':p_ind,
               'post_admission_min_score':p_post,'pre_admission_competitive':p_pre}
        failures=[]
        for method in ('greedy_class_matched','uncontested_first_matched',
                       'random_class_matched','owner_random_rank_matched'):
            pool,err=matched(costs,eligible,quotas,method,seed+54321,owner,valid_owner)
            if err:failures.append(err)
            else:pools[method]=pool
        pre_sig=signature(p_pre,candidate_idx)
        d={'split':seed,'protocol':args.protocol,'scene':args.scene,'image_shape':[h,w,b],
           'support_count':len(support),'evaluation_count':len(eval_idx),
           'candidate_count':len(candidate_idx),'eval_candidate_overlap':int(np.intersect1d(candidate_idx,eval_idx).size),
           'eval_support_overlap':int(np.intersect1d(support,eval_idx).size),
           'candidate_support_overlap':int(np.intersect1d(support,candidate_idx).size),
           'conflict_fraction':float(np.mean(eligible.sum(axis=1)>1)),
           'claimed_by_class':np.sum(eligible,axis=0).astype(int).tolist(),
           'owned_by_class':owned_count.tolist(),'pre_counts':quotas.tolist(),
           'heldout_info':partition_meta,'unavailable_controls':failures,'controls':{}}
        for method,pool in pools.items():
            ids,yy,ss=pool
            sig=signature(pool,candidate_idx)
            intersection=len(sig & pre_sig);union=len(sig | pre_sig)
            ds={'pool_size':len(ids),'duplicate_ids':int(len(ids)-len(np.unique(ids))),
                'class_counts':np.bincount(yy,minlength=len(cls)).tolist(),
                'same_as_pre':bool(sig==pre_sig and len(ids)==len(p_pre[0])),
                'pair_jaccard_to_pre':float(intersection/union) if union else 1.0,
                'different_pairs_from_pre':int(union-intersection),
                'pool_digest_sha256':hashlib.sha256(str(sorted(sig)).encode()).hexdigest()}
            # Label accuracy is diagnostic only, and only on labelled pixels whose GT
            # was never used by selectors. Do not compare it to held-out OA.
            global_ix=candidate_idx[ids]
            known=labels[global_ix]>0
            ds['diagnostic_labelled_pool_count']=int(known.sum())
            ds['diagnostic_labelled_pool_accuracy']=float(np.mean(labels[global_ix[known]]==cls[yy[known]])) if known.any() else None
            d['controls'][method]=ds
            if method not in ('support_only','independent','post_admission_min_score','pre_admission_competitive'):
                if ds['class_counts']!=quotas.tolist():raise AssertionError('Matched control quotas differ')
        print(f'{args.scene} {args.protocol} split={seed} eval={len(eval_idx)} candidates={len(candidate_idx)} conflicts={d["conflict_fraction"]:.3f}',flush=True)
        for model_seed in model_seeds:
            for method,pool in pools.items():
                ix,yy,_=pool
                train_ids=np.r_[support,candidate_idx[ix]]
                train_y=np.r_[labels[support],cls[yy]]
                T=pca.transform(scaler.transform(X[train_ids])).astype(np.float32)
                oa,aa=eval_model(T,train_y,E,labels[eval_idx],model_seed,args.trees)
                row={'scene':args.scene,'protocol':args.protocol,'split':seed,
                     'model_seed':model_seed,'method':method,'OA':round(float(oa),5),
                     'AA':round(float(aa),5),'support_n':len(support),
                     'pseudo_n':len(ix),'eval_n':len(eval_idx),
                     'conflict_fraction':round(d['conflict_fraction'],5)}
                rows.append(row)
                print(row,flush=True)
            atomic_csv(out/'results.csv',rows)
        diagnostics.append(d)
        (out/f'diagnostic_split_{seed}.json').write_text(json.dumps(d,indent=2),encoding='utf-8')
        (out/'diagnostics_all.json').write_text(json.dumps(diagnostics,indent=2),encoding='utf-8')
        print('Finished split',seed,'seconds',round(time.time()-start,2),flush=True)
    summary=paired_summary(rows,METHODS)
    summary['settings']=vars(args)
    summary['warning']='Exploratory HSI-only RF experiments. No LiDAR. Same-scene pixel experiment is not spatially independent. Controls with proposed-derived quotas are diagnostic and not deployable baselines without those quotas.'
    summary['audit_flags']={
        'all_eval_candidate_disjoint':all(d['eval_candidate_overlap']==0 for d in diagnostics),
        'all_eval_support_disjoint':all(d['eval_support_overlap']==0 for d in diagnostics),
        'class_matched_same_as_proposed_splits':{m:sum(d['controls'].get(m,{}).get('same_as_pre',False) for d in diagnostics)
                         for m in METHODS if m not in ('support_only','independent','post_admission_min_score','pre_admission_competitive')},
        'infeasible_controls':{str(d['split']):d['unavailable_controls'] for d in diagnostics if d['unavailable_controls']},
    }
    other_methods=['greedy_class_matched','uncontested_first_matched','random_class_matched','owner_random_rank_matched']
    if all(all(d['controls'].get(m,{}).get('same_as_pre',False) for m in other_methods if m in d['controls']) for d in diagnostics):
        raise AssertionError('All controls recreate the proposed pool; this does not identify a causal effect')
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print('SUMMARY',json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
