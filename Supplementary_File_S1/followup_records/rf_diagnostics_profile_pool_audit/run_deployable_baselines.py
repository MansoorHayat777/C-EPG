"""MUUFL independent deployable conflict-admission controls.
Never modifies existing PGPL code. HSI+LiDAR RF diagnostic, not full PGPL.
"""
import argparse, csv, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.stats import t as student_t
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score

SPLITS=[42,123,2021,3407,9999]
MODEL_SEEDS=[2026,1337,3407]
LEVELS=[0,0.25,0.5,0.75,1.0]
EPS=1e-12

def files(root):
    d=root/'MUUFL'
    def mat(n,preferred):
        p=d/n
        if not p.exists(): raise FileNotFoundError(f'Missing MUUFL input: {p}')
        raw=loadmat(p)
        if preferred in raw: return raw[preferred]
        keys=[k for k in raw if not k.startswith('__')]
        if len(keys)!=1:raise ValueError(f'Ambiguous MATLAB keys in {p}: {keys}')
        return raw[keys[0]]
    hsi=np.asarray(mat('HSI.mat','HSI'),dtype=np.float32)
    lidar=np.asarray(mat('LiDAR.mat','LiDAR'),dtype=np.float32)
    gt=np.asarray(mat('gt.mat','gt'),dtype=np.int32)
    tr=np.asarray(mat('mask_train_150.mat','mask_train'),dtype=np.int32)
    te=np.asarray(mat('mask_test_150.mat','mask_test'),dtype=np.int32)
    if lidar.ndim==3:lidar=lidar[...,0]
    gt[gt<0]=0
    if hsi.shape[:2]!=gt.shape or lidar.shape!=gt.shape:raise ValueError('Shape mismatch')
    if tr.shape!=gt.shape or te.shape!=gt.shape:raise ValueError('Train/test shape mismatch')
    return hsi,lidar,gt,tr,te

def basic_masks(hsi,lidar,gt,tr,te):
    valid=np.all(np.isfinite(hsi),axis=2)&np.isfinite(lidar)&(np.linalg.norm(hsi,axis=2)>1e-8)
    eval_mask=(te>0)&(gt>0)&valid
    eligible=valid&~(te>0)&~eval_mask
    if not np.any(eval_mask):raise ValueError('No evaluation labels')
    return eligible,eval_mask

def scores(hsi,lidar,gt,tr,eligible,ev,split,maxcand,ts,th):
    rng=np.random.default_rng(split)
    classes=sorted(int(k) for k in np.unique(tr[(tr>0)&(gt>0)]) if k>0)
    support=[]
    for c in classes:
        rr=np.flatnonzero((tr==c)&(gt==c)&eligible)
        if len(rr)<5:raise ValueError(f'Class {c} has fewer than 5 training-region labels')
        support.extend((int(i),c) for i in rng.choice(rr,5,replace=False))
    support=np.array(support,dtype=np.int64)
    support_ids=support[:,0]; support_cls=support[:,1]
    candidate_mask=eligible.copy().ravel();candidate_mask[support_ids]=False
    rawids=np.flatnonzero(candidate_mask)
    if len(rawids)>maxcand:rawids=np.sort(rng.choice(rawids,maxcand,replace=False))
    if len(set(rawids)&set(np.flatnonzero(ev.ravel()))):raise AssertionError('Eval entered candidates')
    x=hsi.reshape(-1,hsi.shape[-1]);h=lidar.ravel()
    norms=np.linalg.norm(x,axis=1);norms[norms==0]=1
    cand=x[rawids]/norms[rawids,None]
    sc=x[support_ids]/norms[support_ids,None]
    # LiDAR threshold standardized using permitted non-test domain only.
    m=float(np.mean(h[eligible.ravel()]));sd=float(np.std(h[eligible.ravel()]));sd=max(sd,1e-8)
    hs=(h[rawids]-m)/sd;sh=(h[support_ids]-m)/sd
    hr=float(np.ptp(h[eligible.ravel()]/sd));hr=max(hr,1e-8)
    ids=[];labs=[];cost=[]
    for cls in classes:
        sel=support_cls==cls
        spectral=np.arccos(np.clip(cand@sc[sel].T,-1,1)).min(axis=1)
        elevation=np.abs(hs[:,None]-sh[sel][None,:]).min(axis=1)
        gate=(spectral<ts)&(elevation<th)
        ix=np.flatnonzero(gate)
        ids.extend(rawids[ix].tolist());labs.extend([cls]*len(ix))
        cost.extend((spectral[ix]/(np.pi/2)+0.5*elevation[ix]/hr).tolist())
    if not ids:raise RuntimeError('No passing claims. Check thresholds')
    return support, np.asarray(ids,dtype=np.int64),np.asarray(labs,dtype=np.int32),np.asarray(cost,dtype=np.float32),classes,rawids

def group_claims(ids,labs,cost):
    # Unique one claim per pixel-class; no access to ground truth.
    claims={}
    for i,c,s in zip(ids,labs,cost):
        k=int(i); cc=int(c)
        if k not in claims: claims[k]={}
        if cc not in claims[k] or s<claims[k][cc]: claims[k][cc]=float(s)
    for i in claims: claims[i]=sorted([(c,s) for c,s in claims[i].items()],key=lambda x:(x[1],x[0]))
    return claims

def intervene(claims,level,split):
    # Preserves best claim, thins only non-best claims deterministically.
    result={}; n_orig=sum(len(v)>1 for v in claims.values())
    for i,v in claims.items():
        if len(v)==1:result[i]=v;continue
        seed=int(hashlib.sha256(f'{split}|{i}|conflicts'.encode()).hexdigest()[:12],16)
        result[i]=v if seed/float(16**12)<level else v[:1]
    return result,n_orig,sum(len(v)>1 for v in result.values())

def budgets(claims,rho=.10):
    counts={}
    for v in claims.values():
        c=v[0][0];counts[c]=counts.get(c,0)+1
    return {c:max(1,int(np.ceil(rho*n))) for c,n in counts.items()}

def unique_greedy(claims,quota,ownership='best',seed=0):
    # assign first by ownership, then rank within each class by measured cost.
    groups={c:[] for c in quota}
    for i,v in claims.items():
        if ownership=='best': choose=v[0]
        elif ownership=='last':choose=v[-1]
        elif ownership=='hash':
            k=int(hashlib.sha256(f'{seed}|{i}|owner'.encode()).hexdigest()[:12],16)%len(v)
            choose=v[k]
        else:raise ValueError(ownership)
        c,s=choose
        if c in groups:groups[c].append((s,i,c))
    selected=[]
    for c in sorted(quota):
        candidates=sorted(groups[c],key=lambda v:(v[0],v[1]))
        selected.extend(candidates[:max(0,quota[c])])
    return selected

def independent(claims,rho=.10):
    by={}
    for i,v in claims.items():
        for c,s in v:by.setdefault(c,[]).append((s,i,c))
    sel=[]
    for c,vals in sorted(by.items()):
        n=max(1,int(np.ceil(rho*len(vals))))
        sel.extend(sorted(vals,key=lambda z:(z[0],z[1]))[:n])
    return sel

def dedup(pool):
    best={}
    for s,i,c in pool:
        if i not in best or (s,c)<(best[i][0],best[i][2]): best[i]=(s,i,c)
    return list(best.values())

def budget_variant(claims,base,rho,method):
    if method=='owned':return dict(base)
    all_counts={}
    for v in claims.values():
        for c,_ in v:all_counts[c]=all_counts.get(c,0)+1
    cs=sorted(base);total=sum(base.values())
    if method=='uniform':
        b={c:total//len(cs) for c in cs}
        for c in cs[:total%len(cs)]:b[c]+=1
        return b
    if method=='independent_scaled':
        vals=np.asarray([all_counts.get(c,0) for c in cs],dtype=float)
        if vals.sum()==0:return dict(base)
        raw=vals/vals.sum()*total;v=np.floor(raw).astype(int)
        rem=total-sum(v)
        for j in np.argsort(-(raw-v),kind='stable')[:rem]:v[j]+=1
        return {c:int(n) for c,n in zip(cs,v)}
    raise ValueError(method)

def deployable_quota_policy(claims,rho,secondary_weight=0.0):
    """Only raw competing claims and prespecified rho/weight; never proposed quotas.
    Winner is lowest reliability cost. Uncontested claims count fully;
    contested claims contribute secondary_weight to that class budget.
    """
    counts={}
    classes={c for v in claims.values() for c,_ in v}
    for c in classes: counts[c]=0.0
    for v in claims.values():
        c=v[0][0]
        counts[c]+=1.0 if len(v)==1 else float(secondary_weight)
    return {c:max(0,int(np.ceil(rho*counts[c]))) for c in sorted(counts)}

def deployable_select(claims,rho,weight):
    q=deployable_quota_policy(claims,rho,weight)
    # Rank within each winning class by reliability, but budgets do not use proposed pool sizes.
    return unique_greedy(claims,q,'best')

def assess(pool,support,feat,gt,ev_ids,model_seed):
    # Skip duplicate pixel coordinates; independent intentionally retains
    # duplicated entries with conflicting labels (matches old PGPL behavior poorly),
    # so all methods use unique-pixel conflict resolution for fair RF training.
    # Independent selector is reported separately as pre-admission baseline.
    records=np.asarray(pool,dtype=object)
    if len(records):
        ids=np.array([v[1] for v in pool],dtype=np.int64)
        lab=np.array([v[2] for v in pool],dtype=np.int32)
    else:ids=np.array([],dtype=np.int64);lab=np.array([],dtype=np.int32)
    allids=np.concatenate([support[:,0],ids]); alllab=np.concatenate([support[:,1],lab])
    if len(allids)!=len(np.unique(allids)):raise ValueError('Training pixel collision')
    if np.intersect1d(allids,ev_ids).size:raise AssertionError('Evaluation leakage')
    clf=RandomForestClassifier(n_estimators=120,random_state=model_seed,n_jobs=2,min_samples_leaf=1)
    clf.fit(feat[allids],alllab)
    pred=clf.predict(feat[ev_ids]); y=gt.ravel()[ev_ids]
    return 100*accuracy_score(y,pred),100*balanced_accuracy_score(y,pred)

def validate_pool(pool,support,eval_ids,claims,method):
    selected=[i for _,i,_ in pool]
    if len(set(selected))!=len(selected):raise AssertionError('Duplicate selected IDs: '+method)
    if np.intersect1d(selected,support[:,0]).size:raise AssertionError('Support conflict')
    if np.intersect1d(selected,eval_ids).size:raise AssertionError('Eval conflict')
    for s,i,c in pool:
        if c not in dict(claims[i]):raise AssertionError('Nonexistent claim')

def run(args):
    root=Path(args.root);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    hsi,lidar,gt,tr,te=files(root)
    eligible,ev=basic_masks(hsi,lidar,gt,tr,te)
    eid=np.flatnonzero(ev.ravel());rr=np.random.default_rng(18281)
    if len(eid)>args.max_eval: eid=np.sort(rr.choice(eid,args.max_eval,replace=False))
    # Features use unsupervised PCA fit on allowed non-test pixels only.
    X=hsi.reshape(-1,hsi.shape[-1]);allow=np.flatnonzero(eligible.ravel())
    normal=X[allow]; mu=normal.mean(axis=0);std=np.maximum(normal.std(axis=0),1e-5)
    rr=np.random.default_rng(1920);fids=allow if len(allow)<=50000 else rr.choice(allow,50000,replace=False)
    pca=PCA(n_components=min(20,X.shape[1]),random_state=5)
    pca.fit((X[fids]-mu)/std)
    # compute features chunked; keeps RAM bounded
    feat=np.empty((len(X),pca.n_components_+1),dtype=np.float32)
    lflat=lidar.ravel();lm=float(np.mean(lflat[allow]));ls=max(float(np.std(lflat[allow])),1e-6)
    for a in range(0,len(X),50000):
        b=min(len(X),a+50000)
        feat[a:b,:-1]=pca.transform((X[a:b]-mu)/std)
        feat[a:b,-1]=(lflat[a:b]-lm)/ls
    if not np.all(np.isfinite(feat[eid])):raise ValueError('Non-finite eval feature')
    params={'splits':SPLITS,'model_seeds':MODEL_SEEDS,'rho':args.rho,'max_candidates':args.max_candidates,
            'max_eval':args.max_eval,'gate_sam':args.t_sam,'gate_height':args.t_h,
            'intervention':'secondary-claim thinning, best claim preserved; not independent manipulation of physical overlap',
            'methodology':'MUUFL HSI+LiDAR pixel RF diagnostic; NOT PGPL/CPST full neural training; pre-registered conflict weights 0, 0.5, 0.75',
            'protocol':'train-mask five support samples per class, fixed held-out test mask; PCA fitted without test mask; shared classifier seeds',
            'limitations':'pixel-neighbour correlations remain; no proposed-derived quotas for deployable controls; unequal realized class counts are reported and cannot isolate ownership alone'}
    (out/'protocol.json').write_text(json.dumps(params,indent=2))
    records=[];pools=[]
    for split in SPLITS:
        support,ids,clab,cost,classes,rawids=scores(hsi,lidar,gt,tr,eligible,ev,split,args.max_candidates,args.t_sam,args.t_h)
        original=group_claims(ids,clab,cost)
        conflict_fraction=sum(len(v)>1 for v in original.values())/max(1,len(original))
        print(f'SPLIT {split}: eligible pixels {len(original)}, conflict fraction {conflict_fraction:.3f}',flush=True)
        tasks=[]
        # Pre-register rho and secondary claim weights. No proposed-derived class quotas.
        qpre=budgets(original,args.rho)
        proposed=unique_greedy(original,qpre,'best')
        post=dedup(independent(original,args.rho))
        for meth,pool in [
            ('proposed',proposed),
            ('post_admission',post),
            ('uncontested_only',deployable_select(original,args.rho,0.0)),
            ('half_conflict_budget',deployable_select(original,args.rho,0.5)),
            ('three_quarter_conflict_budget',deployable_select(original,args.rho,0.75)),
        ]:
            tasks.append(('D',1.0,meth,pool,original,qpre))
        # Pool audits and outcomes; pool composition fixed over model seeds.
        for exp,level,meth,pool,claims,q in tasks:
            validate_pool(pool,support,eid,claims,meth)
            classes_selected={str(c):sum(v[2]==c for v in pool) for c in classes}
            purity_known=[gt.ravel()[i]==c for _,i,c in pool if gt.ravel()[i]>0]
            pool_key=f'{exp}_{level}_{meth}'
            digest=hashlib.sha256(str(sorted((i,c) for _,i,c in pool)).encode()).hexdigest()
            pools.append({'experiment':exp,'split':split,'level':level,'method':meth,'n_pseudo':len(pool),
                          'pool_sha256':digest,'class_counts':json.dumps(classes_selected,sort_keys=True),
                          'known_gt_purity_diagnostic':round(float(np.mean(purity_known)),4) if purity_known else '',
                          'n_known_gt_pseudo':len(purity_known),
                          'n_conflicted_candidate_pixels':sum(len(v)>1 for v in claims.values()),
                          'n_unique_candidates':len(claims)})
            for ms in MODEL_SEEDS:
                oa,aa=assess(pool,support,feat,gt,eid,ms)
                records.append({'experiment':exp,'split':split,'model_seed':ms,'level':level,'method':meth,
                                'OA':round(oa,6),'AA':round(aa,6),'n_pseudo':len(pool),'pool_sha256':digest})
            print(f'  {pool_key} n={len(pool)} OA={np.mean([r["OA"] for r in records[-3:]]):.2f}',flush=True)
    def csvout(name,arr):
        with (out/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(arr[0]));w.writeheader();w.writerows(arr)
    csvout('downstream_runs.csv',records);csvout('pool_audit.csv',pools)
    summarize_deployable(records,pools,out)
    print('DONE:',out.resolve(),flush=True)

def summarize_deployable(records,pools,out):
    by={}
    for r in records:
        key=(r['method'],r['split'])
        by.setdefault(key,[]).append(float(r['OA']))
    means={key:float(np.mean(v)) for key,v in by.items() if len(v)==len(MODEL_SEEDS)}
    baseline='proposed'
    methods=sorted({x[0] for x in means if x[0]!=baseline})
    report=[]
    for method in methods:
        diffs=[]
        for split in SPLITS:
            a=means.get((baseline,split)); b=means.get((method,split))
            if a is not None and b is not None: diffs.append(a-b)
        if not diffs: continue
        arr=np.asarray(diffs,dtype=float)
        ci=[None,None]
        if len(arr)>1:
            e=float(student_t.ppf(.975,len(arr)-1)*np.std(arr,ddof=1)/np.sqrt(len(arr)))
            ci=[float(arr.mean()-e),float(arr.mean()+e)]
        report.append({'contrast':f'{baseline} minus {method}',
                       'n_split_units':len(arr), 'positive_splits':int((arr>0).sum()),
                       'mean_OA_difference_pp':float(arr.mean()),'t95_CI_pp':ci,
                       'paired_split_differences_pp':dict(zip(map(str,SPLITS),map(float,arr)))})
    count_by_method={}
    for p in pools: count_by_method.setdefault(p['method'],[]).append(int(p['n_pseudo']))
    summary={'contrasts':report,'mean_pseudo_count':{k:float(np.mean(v)) for k,v in count_by_method.items()},
    'protocol_warning':'Exploratory HSI+LiDAR Random Forest, not full PGPL. Reused five split seeds; three RF seeds averaged within each split. Policies have unequal realized class counts.'}
    (out/'deployable_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    with (out/'deployable_summary.txt').open('w',encoding='utf-8') as f:
        f.write('Deployable quota policy comparison. Proposed quota NOT used by control quota calculations.\n')
        for x in report:f.write(f"{x['contrast']}: {x['mean_OA_difference_pp']:+.3f} pp; wins {x['positive_splits']}/{x['n_split_units']}; CI {x['t95_CI_pp']}\n")
    print((out/'deployable_summary.txt').read_text())

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--root',default='data');a.add_argument('--out',default='study_2027/final_checks/deployable')
    a.add_argument('--rho',type=float,default=.1);a.add_argument('--max-candidates',type=int,default=20000)
    a.add_argument('--max-eval',type=int,default=8000);a.add_argument('--t-sam',type=float,default=.15)
    a.add_argument('--t-h',type=float,default=.75)
    a=a.parse_args();run(a)
