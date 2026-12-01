"""Cross-modality few-shot competitive admission study.
Independent research adaptation: NOT the original PGPL network or benchmark protocol.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, random, sys, time, traceback
from pathlib import Path
import numpy as np

METHODS = ('independent', 'post_admission', 'competitive', 'uncontested_first')
SPLITS = (42, 123, 2021, 3407, 9999)
MODEL_SEEDS = (2026, 1337, 3407)


def log(*a): print(*a, flush=True)
def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    p=path.with_suffix('.tmp'); p.write_text(json.dumps(obj,indent=2,default=str),encoding='utf8'); p.replace(path)
def sha(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def read_mat(path, key):
    import scipy.io as sio
    return sio.loadmat(str(path), variable_names=[key])[key]


def load_tiff_backed(path, cache_dir):
    """Return disk-backed TIFF data, converting compressed TIFFs only once.

    GeoTIFF tiles and compressed annotation maps cannot always be memory mapped
    directly. This creates a NumPy .npy cache with an atomic rename, retaining
    the TIFF's original shape, dtype, and array order. No label information is
    used to construct pseudo-label candidates from the cached annotation.
    """
    import tifffile
    try:
        return tifffile.memmap(str(path))
    except ValueError as exc:
        log('TIFF not directly memory-mappable:', path.name, '|', str(exc))
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Size and mtime ensure an updated source file invalidates an old cache.
    stat=path.stat()
    cache_file=cache_dir / f'{path.stem}_{stat.st_size}_{stat.st_mtime_ns}.npy'
    if cache_file.exists():
        try:
            return np.load(cache_file, mmap_mode='r', allow_pickle=False)
        except (ValueError, OSError):
            log('Invalid TIFF cache; rebuilding:', cache_file.name)
            cache_file.unlink()
    log('Creating on-disk array cache for', path.name, '(one time)')
    import tempfile
    with tempfile.NamedTemporaryFile(prefix=path.stem+'_', suffix='.npy', dir=cache_dir, delete=False) as f:
        temp=Path(f.name)
    try:
        # tifffile may need the imagecodecs package for some compression types.
        arr=tifffile.imread(str(path))
        np.save(temp, arr, allow_pickle=False)
        del arr
        temp.replace(cache_file)
    except Exception:
        temp.unlink(missing_ok=True)
        raise
    return np.load(cache_file, mmap_mode='r', allow_pickle=False)


def load_scene(project, name):
    root=project/'data'/'_incoming'
    if name=='BerlinHSISAR':
        d=root/'Berlin_HSI_SAR'/'extracted'/'Datasets'/'HS-SAR Berlin'
        required=[d/x for x in ('data_HS_LR.mat','data_SAR_HR.mat','TrainImage.mat','TestImage.mat')]
        if not all(x.exists() for x in required): raise FileNotFoundError('Berlin missing: '+', '.join(map(str,[x for x in required if not x.exists()])))
        cache=project/'study_2027'/'cross_modal'/'cache'
        cache.mkdir(parents=True,exist_ok=True)
        # Convert large MATLAB float64 cubes to disk-backed float32 once. Do not reload 1.6GB per experiment.
        hsi_path=cache/'berlin_hsi_float32.npy'; sar_path=cache/'berlin_sar_log_float32.npy'
        if not hsi_path.exists():
            from numpy.lib.format import open_memmap
            log('Converting Berlin HSI to memory-mapped float32 (one-time)...')
            data=read_mat(d/'data_HS_LR.mat','data_HS_LR')
            out=open_memmap(hsi_path,mode='w+',dtype='float32',shape=data.shape)
            for row in range(0,data.shape[0],64): out[row:row+64]=data[row:row+64].astype('float32')
            out.flush(); del out,data
        if not sar_path.exists():
            from numpy.lib.format import open_memmap
            log('Converting Berlin SAR to log1p float32 (one-time)...')
            data=read_mat(d/'data_SAR_HR.mat','data_SAR_HR')
            out=open_memmap(sar_path,mode='w+',dtype='float32',shape=data.shape)
            for row in range(0,data.shape[0],64): out[row:row+64]=np.log1p(np.clip(data[row:row+64],0,None)).astype('float32')
            out.flush(); del out,data
        x=np.load(hsi_path,mmap_mode='r'); z=np.load(sar_path,mmap_mode='r')
        train=read_mat(d/'TrainImage.mat','TrainImage').astype('int16')
        test=read_mat(d/'TestImage.mat','TestImage').astype('int16')
        if x.shape[:2]!=z.shape[:2] or x.shape[:2]!=train.shape or train.shape!=test.shape: raise ValueError('Berlin arrays misaligned')
        if np.any((train>0)&(test>0)): raise ValueError('OFFICIAL TRAIN TEST LEAKAGE')
        meta={'dataset':'BerlinHSISAR','modality_a':'HSI','modality_b':'SAR','source':'S2FL processed Berlin','test':'official released TestImage','label_disjoint':True,'patch_spatially_disjoint':False}
        return x,z,train,test,meta
    import tifffile
    d=root/'DLR_MSLCC'/'extracted'/'multi_sensor_landcover_classification'
    city='Berlin' if name=='DLRBerlin' else 'Munich'
    s1=d/'images'/f'{city}_s1.tif'; s2=d/'images'/f'{city}_s2.tif'; annotation=d/'annotations'/f'{city.lower()}_anno.tif'
    for p in (s1,s2,annotation):
        if not p.exists(): raise FileNotFoundError(str(p))
    cache=project/'study_2027'/'cross_modal'/'cache'/'dlr_tiff'
    x=load_tiff_backed(s2,cache); z=load_tiff_backed(s1,cache); gt=load_tiff_backed(annotation,cache)
    if x.ndim!=3: raise ValueError(f'Unexpected Sentinel-2 dimensions: {x.shape}')
    if x.shape[0] in (4,8,12,13) and x.shape[1:]==gt.shape: x=np.moveaxis(x,0,-1)
    if x.shape[:2]!=gt.shape or z.shape!=gt.shape: raise ValueError('DLR alignment error')
    # For DLR, masks built in make_split using geographically distinct columns.
    meta={'dataset':name,'modality_a':'Sentinel-2 multispectral','modality_b':'Sentinel-1 SAR','source':'DLR MSLCC', 'test':'fixed right-side spatial holdout','label_disjoint':True,'patch_spatially_disjoint':True}
    return x,z,gt,None,meta


def coords_sample(ids, n, seed):
    if len(ids)<=n:return np.sort(ids)
    r=np.random.default_rng(seed)
    return np.sort(r.choice(ids,size=n,replace=False))


def make_split(scene, name, split_seed, args):
    x,z,train,test,meta=scene; H,W=x.shape[:2]
    rng=np.random.default_rng(split_seed)
    if name=='BerlinHSISAR':
        # Official test pixels NEVER in candidates or normalization.
        official_test=(test>0)
        known=train>0
        classes=np.unique(train[known]); classes=classes[(classes>0)&(classes<255)]
        support=[]
        for k in classes:
            ids=np.flatnonzero(train.reshape(-1)==k)
            if len(ids)<args.shots:raise ValueError(f'Class {k}: not enough support')
            support.extend(rng.choice(ids,size=args.shots,replace=False).tolist())
        support=np.sort(np.asarray(support,dtype=np.int64))
        valid=np.ones((H,W),dtype=bool)
        # Label-blind data validity. Restrict image eval to released labelled test pixels.
        valid&=~official_test
        candidate=np.flatnonzero(valid.reshape(-1));candidate=np.setdiff1d(candidate,support,assume_unique=False)
        candidates=coords_sample(candidate,args.candidates,split_seed+313)
        ids_eval=np.flatnonzero(official_test); ids_eval=coords_sample(ids_eval,args.eval_pixels,7777) # fixed across splits
        support_y=train.reshape(-1)[support]
        eval_y=test.reshape(-1)[ids_eval]
    else:
        gt=train
        # 0 and 255 are treated as unknown/ignore by default. Remaining labels remapped below.
        # Sample coarse grid for metadata inspection without loading ~50M elements unnecessarily.
        sample=gt[::19,::19]
        classes=np.unique(sample); classes=classes[(classes>0)&(classes<255)]
        if not len(classes):raise ValueError('No positive DLR annotation values; inspect annotation coding')
        # Spatially disjoint train/test with a 10%-width buffer.
        cut_train=int(W*.60); cut_eval=int(W*.70)
        pool=[]; eval_id=[]
        for k in classes:
            # Use strided traversals for predictable bounded memory; per-class sampling uses seed in each split.
            tmask=(gt[:,:cut_train]==k); e_mask=(gt[:,cut_eval:]==k)
            local=np.flatnonzero(tmask)
            ev=np.flatnonzero(e_mask)
            if len(local)<args.shots:raise ValueError(f'DLR class {k}: only {len(local)} training pixels in left spatial region')
            pool.append((int(k),local))
            if len(ev):eval_id.append((int(k),ev))
        keep_classes=np.array([k for k,arr in pool if any(k==q for q,_ in eval_id)],dtype=np.int16)
        if len(keep_classes)<2:raise ValueError('DLR split has fewer than two classes in both regions')
        support=[]
        for k,local in pool:
            if k not in keep_classes:continue
            chosen=rng.choice(local,size=args.shots,replace=False)
            support.extend((chosen//cut_train*W + chosen%cut_train).tolist())
        support=np.sort(np.asarray(support,dtype=np.int64))
        # Sample label-blind candidate positions without constructing an enormous
        # full-scene array of integer indices (large DLR images can exceed RAM).
        rng_candidates=np.random.default_rng(split_seed+313)
        raw=np.sort(rng_candidates.choice(H*cut_train,
            size=min(args.candidates*2,H*cut_train),replace=False))
        candidates=raw//cut_train*W+raw%cut_train
        candidates=np.setdiff1d(candidates,support,assume_unique=False)
        candidates=coords_sample(candidates,args.candidates,split_seed+319)
        eval_each=max(1,args.eval_pixels//len(keep_classes)); ids_eval=[]
        for k,local in eval_id:
            if k not in keep_classes:continue
            chosen=coords_sample(local,eval_each,7777+k)
            ids_eval.extend((chosen//(W-cut_eval)*W + chosen%(W-cut_eval)+cut_eval).tolist())
        ids_eval=np.sort(np.asarray(ids_eval,dtype=np.int64))
        support_y=gt.reshape(-1)[support].astype('int16')
        eval_y=gt.reshape(-1)[ids_eval].astype('int16')
    unique=np.unique(support_y); unique.sort()
    # All eval labels must belong to the support-defined classes. DLR rebalanced heldout by class.
    ok=np.isin(eval_y,unique); ids_eval=ids_eval[ok]; eval_y=eval_y[ok]
    mapper={int(k):int(i) for i,k in enumerate(unique)}
    support_y=np.array([mapper[int(q)] for q in support_y],dtype=np.int64)
    eval_y=np.array([mapper[int(q)] for q in eval_y],dtype=np.int64)
    if len(eval_y)==0:raise ValueError('No evaluation examples')
    if len(np.intersect1d(candidates,ids_eval)) or len(np.intersect1d(support,ids_eval)) or len(np.intersect1d(support,candidates)):
        raise RuntimeError('Index leakage')
    if name=='BerlinHSISAR' and np.any(test.reshape(-1)[candidates]>0):raise RuntimeError('Official Berlin test used in candidate pool')
    return {'support':support,'support_y':support_y,'candidate':candidates,'eval':ids_eval,'eval_y':eval_y,'classes':unique.tolist(),'label_map':mapper,'seed':split_seed}


def extract_vectors(cube, ids, W, transform=None):
    rr=ids//W;cc=ids%W
    a=np.asarray(cube[rr,cc],dtype=np.float32)
    if a.ndim==1:a=a[:,None]
    if transform=='log':a=np.log1p(np.clip(a,0,None))
    a=np.nan_to_num(a,nan=0,posinf=0,neginf=0)
    return a


def normalize_vectors(scene, protocol, name):
    x,z,_,_,_=scene; W=x.shape[1]
    # Shared label-blind calibration, strictly non-evaluation (support and candidate only).
    ids=np.unique(np.concatenate([protocol['support'],protocol['candidate']]))
    ref=coords_sample(ids,min(len(ids),15000),protocol['seed']+900)
    xa=extract_vectors(x,ref,W); zb=extract_vectors(z,ref,W,transform='log' if name!='BerlinHSISAR' else None)
    xmean=xa.mean(0); xstd=np.maximum(xa.std(0),1e-5)
    zmean=zb.mean(0); zstd=np.maximum(zb.std(0),1e-5)
    v={}
    for key in ('support','candidate','eval'):
        idx=protocol[key]
        aa=extract_vectors(x,idx,W);bb=extract_vectors(z,idx,W,transform='log' if name!='BerlinHSISAR' else None)
        aa=np.clip((aa-xmean)/xstd,-10,10);bb=np.clip((bb-zmean)/zstd,-10,10)
        v[key]=(aa.astype('float32'),bb.astype('float32'))
    return v,{'xmean_sha256':sha(xmean),'xstd_sha256':sha(xstd),'zmean_sha256':sha(zmean),'zstd_sha256':sha(zstd)}


def claims_and_pools(v, split, args):
    # Spectral-angle and normalized cross-modal Euclidean reliability to nearest support.
    a,b=v['candidate']; sa,sb=v['support']; yy=split['support_y']; n=len(a); K=len(np.unique(yy))
    an=a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-9)
    san=sa/np.maximum(np.linalg.norm(sa,axis=1,keepdims=True),1e-9)
    score=np.zeros((n,K),dtype='float32'); spectral=np.zeros_like(score); sar=np.zeros_like(score)
    for k in range(K):
        keep=yy==k
        sims=np.clip(an@san[keep].T,-1,1)
        spectral[:,k]=np.arccos(sims).min(axis=1)
        sar[:,k]=np.linalg.norm(b[:,None,:]-sb[None,keep,:],axis=2).min(axis=1)/np.sqrt(b.shape[1])
    # Candidate quantile thresholds are label blind and shared by all selectors. Fixed before labels or model are evaluated.
    qsam=np.quantile(spectral,args.sam_quantile,axis=0)
    qsar=np.quantile(sar,args.sar_quantile,axis=0)
    eligibility=(spectral<=qsam[None,:])&(sar<=qsar[None,:])
    # Ensure each class has available candidates without consulting labels, by expanding its two gates if needed.
    for k in range(K):
        if eligibility[:,k].sum()<args.min_claims:
            qsam[k]=np.quantile(spectral[:,k],min(.98,args.sam_quantile+.25))
            qsar[k]=np.quantile(sar[:,k],min(.98,args.sar_quantile+.25))
            eligibility[:,k]=(spectral[:,k]<=qsam[k])&(sar[:,k]<=qsar[k])
    score=spectral/np.pi + args.radar_weight*sar/(np.median(sar)+1e-6)
    N=n; C=eligibility.sum(1); best=np.argmin(np.where(eligibility,score,np.inf),axis=1)
    winner=np.where(C>0,best,-1)
    B=max(1,int(np.ceil(args.rho*np.count_nonzero(C>0)/K)))
    indices=np.arange(n,dtype=np.int64)
    # Stable cost then global ID ordering, identical across methods.
    def select_order(mask,k,quota):
        sub=indices[mask]
        if not len(sub):return sub
        order=np.lexsort((split['candidate'][sub],score[sub,k].astype('float64')))
        return sub[order[:max(0,quota)]]
    pools={}
    # Canonical proposed: owned-quota based on owned population; remaining methods natural per-class quotas.
    pre=np.full(n,-1,dtype=np.int16)
    for k in range(K):
        owned=winner==k
        take=select_order(owned,k,int(np.ceil(args.rho*owned.sum())))
        pre[take]=k
    pools['competitive']=pre
    # Independent: per-class admissions overwrite earlier class labels; post: resolve conflicts AFTER per-class quotas.
    indep=np.full(n,-1,dtype=np.int16)
    post_claims=np.zeros((n,K),dtype=bool)
    for k in range(K):
        take=select_order(eligibility[:,k],k,int(np.ceil(args.rho*eligibility[:,k].sum())))
        indep[take]=k
        post_claims[take,k]=True
    post=np.full(n,-1,dtype=np.int16)
    shared=post_claims.any(1)
    post[shared]=np.argmin(np.where(post_claims[shared],score[shared],np.inf),axis=1).astype(np.int16)
    pools['independent']=indep;pools['post_admission']=post
    # Deployable conflict-aware comparator: prioritize uncontested owners; reserve quota determined by owned candidate counts.
    simple=np.full(n,-1,dtype=np.int16)
    for k in range(K):
        quota=int(np.ceil(args.rho*np.sum(winner==k)))
        uncontested=(winner==k)&(C==1)
        take=select_order(uncontested,k,quota)
        if len(take)<quota:
            remain=(winner==k)&(C>1)
            more=select_order(remain,k,quota-len(take))
            take=np.concatenate([take,more])
        simple[take]=k
    pools['uncontested_first']=simple
    audits={name:{'n_pseudo':int((arr>=0).sum()),'per_class':[int((arr==k).sum()) for k in range(K)],'pool_sha256':sha(np.stack([split['candidate'][arr>=0],arr[arr>=0]],axis=1))} for name,arr in pools.items()}
    diagnostics={'candidate_n':N,'claimed_n':int((C>0).sum()),'multi_claim_n':int((C>1).sum()),'overlap_fraction':float((C>1).sum()/max(1,(C>0).sum())),'sam_thresholds':qsam.tolist(),'radar_thresholds':qsar.tolist(),'audits':audits}
    return pools,diagnostics


def neural_run(v, split, pools, method, seed, args, output):
    import torch
    from torch import nn
    from torch.utils.data import TensorDataset,DataLoader
    torch.set_num_threads(min(8,os.cpu_count() or 2))
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    device=torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    a,b=v['support']; ca,cb=v['candidate'];ea,eb=v['eval']
    labels=split['support_y']; arr=pools[method]
    keep=arr>=0
    tr_a=np.concatenate([a,ca[keep]]);tr_b=np.concatenate([b,cb[keep]])
    tr_y=np.concatenate([labels,arr[keep].astype('int64')])
    trusted=np.concatenate([np.ones(len(labels),dtype=bool),np.zeros(int(keep.sum()),dtype=bool)])
    K=int(np.max(labels))+1
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.first=nn.Sequential(nn.Linear(a.shape[1],128),nn.LayerNorm(128),nn.GELU(),nn.Linear(128,64),nn.GELU())
            self.second=nn.Sequential(nn.Linear(b.shape[1],64),nn.LayerNorm(64),nn.GELU(),nn.Linear(64,32),nn.GELU())
            self.classifier=nn.Sequential(nn.Linear(96,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,K))
        def forward(self,x,z):return self.classifier(torch.cat([self.first(x),self.second(z)],1))
    net=Net().to(device);criterion=nn.CrossEntropyLoss()
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=1e-4)
    source_a=torch.as_tensor(tr_a,dtype=torch.float32);source_b=torch.as_tensor(tr_b,dtype=torch.float32)
    source_y=torch.as_tensor(tr_y,dtype=torch.long)
    confidence=np.ones(len(tr_y),dtype='float32')
    # Momentum-smoothed refinement of pseudo labels, never modify seed labels.
    def infer(inputs_a,inputs_b,batch=2048):
        net.eval();outs=[]
        with torch.inference_mode():
            for i in range(0,len(inputs_a),batch):
                xa=torch.as_tensor(np.asarray(inputs_a[i:i+batch]),device=device,dtype=torch.float32)
                xb=torch.as_tensor(np.asarray(inputs_b[i:i+batch]),device=device,dtype=torch.float32)
                outs.append(net(xa,xb).softmax(1).cpu().numpy())
        return np.concatenate(outs,axis=0)
    phases=(('warmup',args.warmup_epochs,args.lr),('expansion',args.expansion_epochs,args.lr*.5),('fine_tune',args.finetune_epochs,args.lr*.1))
    times={};history=[];active_ids=np.arange(len(tr_y))
    reserve_a=ca[~keep];reserve_b=cb[~keep]
    reserve_active=np.ones(len(reserve_a),dtype=bool)
    n_expanded=0
    # Not the original PGPL network. This is a controlled two-stream point-feature adaptation.
    for phase,epochs,lr in phases:
        for group in opt.param_groups:group['lr']=lr
        if phase=='warmup':active_ids=np.arange(len(tr_y))
        if phase=='fine_tune':active_ids=np.arange(len(tr_y))
        started=time.perf_counter()
        for epoch in range(epochs):
            net.train();order=np.random.default_rng(seed+epoch+{'warmup':0,'expansion':10000,'fine_tune':30000}[phase]).permutation(active_ids)
            for start in range(0,len(order),args.batch_size):
                sel=order[start:start+args.batch_size]
                xa=source_a[sel].to(device);xb=source_b[sel].to(device);yy=source_y[sel].to(device)
                opt.zero_grad(set_to_none=True);loss=criterion(net(xa,xb),yy);loss.backward();opt.step()
            if phase=='expansion' and (epoch+1)%args.refinement_interval==0:
                # Confidence-guided expansion from the label-hidden reserve.
                available=np.flatnonzero(reserve_active)
                if len(available):
                    draw=np.random.default_rng(seed+epoch+721).choice(available,size=min(300,len(available)),replace=False)
                    probs=infer(reserve_a[draw],reserve_b[draw])
                    progress=(epoch+1)/max(1,epochs)
                    threshold=.99 if progress<.3 else (.92 if progress>=.85 else .99-(progress-.3)*(.07/.55))
                    pred=probs.argmax(1);conf=probs.max(1)
                    chosen=[]
                    for cls in range(K):
                        candidates_for_class=np.flatnonzero((pred==cls)&(conf>=threshold))
                        if len(candidates_for_class):
                            order=np.argsort(-conf[candidates_for_class],kind='stable')
                            chosen.extend(candidates_for_class[order[:100]].tolist())
                    if chosen:
                        added=draw[np.asarray(chosen,dtype=np.int64)]
                        reserve_active[added]=False
                        tr_a=np.concatenate([tr_a,reserve_a[added]])
                        tr_b=np.concatenate([tr_b,reserve_b[added]])
                        tr_y=np.concatenate([tr_y,pred[chosen].astype('int64')])
                        trusted=np.concatenate([trusted,np.zeros(len(added),dtype=bool)])
                        confidence=np.concatenate([confidence,conf[chosen].astype('float32')])
                        source_a=torch.as_tensor(tr_a,dtype=torch.float32)
                        source_b=torch.as_tensor(tr_b,dtype=torch.float32)
                        source_y=torch.as_tensor(tr_y,dtype=torch.long)
                        active_ids=np.arange(len(tr_y))
                        n_expanded+=len(added)
                # Refinement of pseudo training labels, retaining seed label integrity.
                pidx=np.flatnonzero(~trusted)
                if len(pidx):
                    r=np.random.default_rng(seed+epoch+555)
                    chosen=r.choice(pidx,size=min(args.refinement_batch,len(pidx)),replace=False)
                    p=infer(tr_a[chosen],tr_b[chosen]);prob=p.max(1);pred=p.argmax(1)
                    confidence[chosen]=.7*confidence[chosen]+.3*prob
                    good=prob>=args.refinement_confidence
                    source_y[chosen[good]]=torch.as_tensor(pred[good],dtype=torch.long)
            if (epoch+1)%max(10,epochs//5)==0 or epoch+1==epochs:
                history.append({'phase':phase,'epoch':epoch+1,'loss':float(loss.detach().cpu())})
                if (epoch+1)%max(20,epochs//2)==0 or epoch+1==epochs:log(f'    {phase} epoch {epoch+1}/{epochs}, loss {history[-1]["loss"]:.4f}')
        times[phase]=round(time.perf_counter()-started,2)
    probs=infer(ea,eb);pred=np.argmax(probs,axis=1)
    y=split['eval_y']; acc=float((pred==y).mean())
    recalls=[float((pred[y==k]==k).mean()) for k in range(K) if np.any(y==k)]
    cm=np.bincount(y*K+pred,minlength=K*K).reshape(K,K)
    actual=cm.sum(1);predicted=cm.sum(0);exp=float((actual*predicted).sum())/float(cm.sum()**2)
    kappa=float((acc-exp)/(1-exp)) if exp<1 else 0
    record={'dataset':args.dataset,'split':int(split['seed']),'model_seed':int(seed),'method':method,'OA':acc*100,'AA':float(np.mean(recalls))*100,'kappa':kappa,'n_eval':len(y),'n_pseudo':int(keep.sum()),'n_expanded':int(n_expanded),'warmup_s':times['warmup'],'expansion_s':times['expansion'],'finetune_s':times['fine_tune']}
    atomic_json(output/'metrics.json',record);atomic_json(output/'training_history.json',history)
    return record


def write_csv(path,rows):
    if not rows:return
    cols=list(rows[0]);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=cols);writer.writeheader();writer.writerows(rows)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--project',default='.')
    p.add_argument('--dataset',choices=['BerlinHSISAR','DLRBerlin','DLRMunich','all'],default='all')
    p.add_argument('--validate-only',action='store_true')
    p.add_argument('--cpu',action='store_true')
    p.add_argument('--shots',type=int,default=5)
    p.add_argument('--candidates',type=int,default=30000)
    p.add_argument('--eval-pixels',type=int,default=8000)
    p.add_argument('--rho',type=float,default=.10)
    p.add_argument('--sam-quantile',type=float,default=.45)
    p.add_argument('--sar-quantile',type=float,default=.45)
    p.add_argument('--radar-weight',type=float,default=.04)
    p.add_argument('--min-claims',type=int,default=100)
    p.add_argument('--warmup-epochs',type=int,default=100)
    p.add_argument('--expansion-epochs',type=int,default=200)
    p.add_argument('--finetune-epochs',type=int,default=10)
    p.add_argument('--refinement-interval',type=int,default=15)
    p.add_argument('--refinement-batch',type=int,default=300)
    p.add_argument('--refinement-confidence',type=float,default=.90)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--batch-size',type=int,default=256)
    p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS))
    p.add_argument('--splits',nargs='+',type=int,default=list(SPLITS))
    p.add_argument('--model-seeds',nargs='+',type=int,default=list(MODEL_SEEDS))
    args=p.parse_args()
    project=Path(args.project).resolve();outroot=project/'study_2027'/'cross_modal'/'results'
    datasets=['BerlinHSISAR','DLRBerlin','DLRMunich'] if args.dataset=='all' else [args.dataset]
    if not args.validate_only:
        import torch
        log('PyTorch:',torch.__version__,'CUDA:',torch.cuda.is_available(), 'GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
    for name in datasets:
        args.dataset=name
        log('\n==========',name,'==========')
        scene=load_scene(project,name)
        x,z,tr,te,meta=scene
        log('SHAPES:',x.shape,z.shape,tr.shape, None if te is None else te.shape)
        if args.validate_only:
            sp=make_split(scene,name,SPLITS[0],args)
            log('SUPPORT:',len(sp['support']),'CANDIDATES:',len(sp['candidate']),'EVAL:',len(sp['eval']),'CLASSES:',sp['classes'])
            log('INDEX DISJOINT: PASS')
            continue
        for split_seed in args.splits:
            split=make_split(scene,name,split_seed,args)
            v,norm=normalize_vectors(scene,split,name)
            pools,diagnostics=claims_and_pools(v,split,args)
            case=outroot/name/f'split_{split_seed}';case.mkdir(parents=True,exist_ok=True)
            audit={'protocol':'Cross-modal two-stream neural adaptation v1; not official PGPL/S2ENet','meta':meta,'split_seed':split_seed,'model_seeds':args.model_seeds,'classes':split['classes'],'support_sha256':sha(split['support']),'candidate_sha256':sha(split['candidate']),'eval_sha256':sha(split['eval']),'normalization':norm,'diagnostics':diagnostics,'configuration':vars(args)}
            atomic_json(case/'protocol_audit.json',audit)
            for method in args.methods:
                for model_seed in args.model_seeds:
                    run_dir=case/method/f'model_{model_seed}'
                    if (run_dir/'metrics.json').exists():
                        log('SKIP completed:',name,split_seed,method,model_seed);continue
                    run_dir.mkdir(parents=True,exist_ok=True)
                    log('RUN',name,split_seed,method,model_seed,'pseudo',diagnostics['audits'][method]['n_pseudo'])
                    try:
                        rec=neural_run(v,split,pools,method,model_seed,args,run_dir)
                        log('  OA:',round(rec['OA'],3),'AA:',round(rec['AA'],3))
                    except Exception as exc:
                        (run_dir/'error.txt').write_text(traceback.format_exc(),encoding='utf8')
                        raise
            rows=[]
            for f in case.glob('*/model_*/metrics.json'):rows.append(json.loads(f.read_text(encoding='utf8')))
            write_csv(case/'all_runs.csv',sorted(rows,key=lambda r:(r['method'],r['model_seed'])))
            log('COMPLETED',name,'split',split_seed,len(rows),'runs')
    if not args.validate_only:
        rows=[]
        for name in datasets:
            for f in (outroot/name).glob('split_*/all_runs.csv'):
                with f.open(newline='',encoding='utf8') as h:rows+=list(csv.DictReader(h))
        write_csv(outroot/'all_runs.csv',rows)
        log('ALL DONE. Results:',outroot)

if __name__=='__main__':main()
