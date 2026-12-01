"""Two transparent exploratory experiments: FixMatch-style class-claim admission
on Berlin HSI-SAR and on NYU Depth V2 RGB-D. NOT original FixMatch or PGPL.

No held-out labels are used for support/candidate scoring or model updates.
NYU scenes are held out by a deterministic scene-group partition. Its classes are
training-frequency-selected native labels, not the official NYU40 protocol.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, os, random, sys, time, traceback
from pathlib import Path
import numpy as np

SPLITS=(42,123,2021,3407,9999)
SEEDS=(2026,1337,3407)
METHODS=('vanilla_fixmatch','independent','post_admission','competitive','uncontested_first','strict_removal_only')

def show(*a): print(*a,flush=True)
def sh(x): return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def writej(p, val):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(val,indent=2,default=str),encoding='utf8');tmp.replace(p)
def savecsv(path,rows):
    if not rows:return
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def nyu_scene_names(f):
    """MATLAB 7.3 scenes: object refs to UTF-16 codepoint arrays."""
    ds=f.get('scenes')
    if ds is None:raise ValueError('NYUv2 file lacks scenes metadata; cannot ensure scene-disjoint evaluation')
    out=[]
    for ref in ds[:].reshape(-1):
        if isinstance(ref,bytes):s=ref.decode('utf8','replace')
        else:
            arr=np.asarray(f[ref]).reshape(-1)
            s=''.join(chr(int(q)) for q in arr if int(q)!=0)
        out.append(s)
    return out

def prepare_nyu(project, grid=18, classes=8):
    import h5py
    raw=project/'data'/'_incoming'/'NYUv2_RGBD'/'nyu_depth_v2_labeled.mat'
    cache=project/'study_2027'/'remaining_experiments'/'cache'
    cache.mkdir(parents=True,exist_ok=True)
    prefix=f'nyu_grid{grid}_top{classes}'
    out=cache/(prefix+'.npz');meta=cache/(prefix+'_metadata.json')
    if out.exists() and meta.exists():
        show('NYUv2 prepared cache:',out)
        return out,meta
    if not raw.exists() or raw.stat().st_size < 1_000_000_000:
        raise FileNotFoundError(f'NYUv2 labelled MAT not downloaded or incomplete: {raw}')
    show('Preparing NYUv2 pixel samples and scene-disjoint groups. This reads the large MAT once.')
    with h5py.File(raw,'r') as f:
        for k in ('images','depths','labels'):
            if k not in f:raise ValueError('Official NYUv2 key missing: '+k)
        ns=nyu_scene_names(f);N=len(ns)
        if N!=1449:raise ValueError(f'Expected 1,449 labelled NYUv2 frames, got {N}')
        images=f['images'];depths=f['depths'];labels=f['labels']
        show('HDF5 shapes:',images.shape,depths.shape,labels.shape)
        # On MATLAB v7.3, every spatial dimension is reversed and frame axis is first.
        if images.shape[0]!=N or labels.shape[0]!=N or depths.shape[0]!=N:
            raise ValueError('Unexpected HDF5 frame ordering; inspect file instead of guessing axes')
        scene_types=sorted(set(ns));rng=np.random.default_rng(451)
        perm=rng.permutation(len(scene_types));cut=round(.75*len(scene_types))
        train_scenes=set(scene_types[i] for i in perm[:cut]);test_scenes=set(scene_types[i] for i in perm[cut:])
        if not train_scenes or not test_scenes:raise ValueError('No scene partition')
        rr=np.arange(grid//2,480,grid);cc=np.arange(grid//2,640,grid)
        ii,jj=np.meshgrid(rr,cc,indexing='ij');ii=ii.ravel();jj=jj.ravel()
        features=[];ys=[];groups=[];ident=[]
        for ix in range(N):
            # Images may be (N,3,W,H), whereas labels/depths are (N,W,H).
            im=np.asarray(images[ix]);dep=np.asarray(depths[ix]);lab=np.asarray(labels[ix])
            if im.shape==(3,640,480):im=im.transpose(2,1,0)
            elif im.shape==(640,480,3):im=im.transpose(1,0,2)
            elif im.shape!=(480,640,3):raise ValueError('NYUv2 unexpected RGB frame shape '+str(im.shape))
            if dep.shape==(640,480):dep=dep.T
            if lab.shape==(640,480):lab=lab.T
            if dep.shape!=(480,640) or lab.shape!=(480,640):raise ValueError('NYUv2 depth/label alignment failed')
            col=im[ii,jj].astype('float32')/255.
            d=dep[ii,jj].astype('float32')
            # RGB 3 + log-depth 1, deliberately no semantic features from held-out labels.
            x=np.column_stack((col,np.log1p(np.clip(d,0,15))))
            x=np.nan_to_num(x,nan=0,posinf=0,neginf=0)
            features.append(x.astype('float32'))
            ys.append(lab[ii,jj].astype('int16'))
            groups.append(np.full(len(ii),0 if ns[ix] in train_scenes else 1,dtype='uint8'))
            ident.append(np.column_stack((np.full(len(ii),ix,dtype='int32'),ii.astype('int32'),jj.astype('int32'))))
            if (ix+1)%250==0:show('  sampled frames',ix+1,'/',N)
        X=np.concatenate(features); Y=np.concatenate(ys); G=np.concatenate(groups); ids=np.concatenate(ident)
        eligible=(G==0)&(Y>0)
        counts=np.bincount(Y[eligible].astype('int64'))
        order=np.argsort(-counts,kind='stable'); top=[int(k) for k in order if k>0 and counts[k]>=40]
        top=top[:classes]
        # Require enough evaluation observations per selected class.
        if len(top)<4:raise ValueError('Fewer than four training classes. Inspect NYUv2 mapping.')
        if any(np.count_nonzero((G==1)&(Y==k))<20 for k in top):
            raise ValueError('A training-frequency selected class has fewer than 20 held-out scene points; do not select classes using test labels.')
        metadata={'dataset':'NYUv2 labelled RGB-D','file':str(raw),'n_frames':N,'n_scenes':len(scene_types),'train_scenes':len(train_scenes),'test_scenes':len(test_scenes),'grid_step':grid,'selected_native_class_ids':top,'class_selection':'top training-scene frequency only; test prevalence used only for protocol validation, never class choice','protocol':'Exploratory pixel feature classification; NOT NYU40 or official 795/654 split','scene_group_partition_seed':451,'n_points':len(X),'n_train_points':int((G==0).sum()),'n_test_points':int((G==1).sum())}
        np.savez(out,features=X,labels=Y,groups=G,pixel_ids=ids,classes=np.asarray(top,dtype='int16'))
        writej(meta,metadata)
        show('NYUv2 cache ready. Native classes:',top,'scene partition:',len(train_scenes),'/',len(test_scenes))
        return out,meta

def load_nyu(project,args):
    npz,meta=prepare_nyu(project,args.nyu_grid,args.nyu_classes)
    with np.load(npz) as z:
        X=z['features'];Y=z['labels'];G=z['groups'];ids=z['pixel_ids'];top=z['classes']
    return {'X':X,'Y':Y,'G':G,'ids':ids,'classes':top.tolist(),'meta':json.loads(meta.read_text())}

def load_berlin(project,args):
    # Reuse previously validated masks and float32 cache; runs without DLR.
    sys.path.insert(0,str(project))
    try: from cross_modal.run import load_scene,make_split,normalize_vectors
    except Exception as exc:raise RuntimeError('Original cross_modal experiment loader absent. Install previous V1.1 package first.') from exc
    d=load_scene(project,'BerlinHSISAR')
    return {'scene':d,'make_split':make_split,'normalize_vectors':normalize_vectors}

def build_split(project,dataset,data,args,split_seed):
    rng=np.random.default_rng(split_seed)
    if dataset=='BerlinHSISAR':
        # The validated old cross-modal loader uses official TestImage for evaluation,
        # never as a source of candidate labels.
        oldargs=argparse.Namespace(shots=args.shots,candidates=args.candidates,eval_pixels=args.eval_pixels)
        sp=data['make_split'](data['scene'],'BerlinHSISAR',split_seed,oldargs)
        vv,norm=data['normalize_vectors'](data['scene'],sp,'BerlinHSISAR')
        arrays={k:np.concatenate(vv[k],axis=1).astype('float32') for k in ('support','candidate','eval')}
        labels={'support':sp['support_y'],'eval':sp['eval_y']}
        ids={k:sp[k] for k in ('support','candidate','eval')}
        return arrays,labels,ids,{'norm':norm,'source':'Official S2FL processed Berlin, point-feature adaptation','class_ids':sp['classes'],'n_classes':len(sp['classes']),'label_disjoint':True,'scene_disjoint':False,'fixed_eval_seed':7777}
    X=data['X'];Y=data['Y'];G=data['G'];top=data['classes']; yy=np.full(len(Y),-1,dtype='int16')
    for idx,k in enumerate(top):yy[Y==k]=idx
    support=[]
    for k in range(len(top)):
        opt=np.flatnonzero((G==0)&(yy==k))
        if len(opt)<args.shots:raise ValueError(f'NYUv2 class {top[k]} too small')
        support.extend(rng.choice(opt,args.shots,replace=False).tolist())
    support=np.sort(np.asarray(support,dtype='int64'))
    train_domain=np.flatnonzero(G==0)
    # Candidate list constructed without looking at candidate ground-truth labels.
    avail=np.setdiff1d(train_domain,support,assume_unique=True)
    cand=np.sort(rng.choice(avail,size=min(args.candidates,len(avail)),replace=False))
    eval_ids=[]
    for k in range(len(top)):
        src=np.flatnonzero((G==1)&(yy==k))
        r=np.random.default_rng(7777+k)
        eval_ids.extend(r.choice(src,size=min(len(src),max(200,args.eval_pixels//len(top))),replace=False).tolist())
    ev=np.sort(np.asarray(eval_ids,dtype='int64'))
    if len(set(support)&set(cand)) or len(set(support)&set(ev)) or len(set(cand)&set(ev)):
        raise RuntimeError('NYUv2 sample overlap')
    # Only support and candidate features set normalization; no test labels or features in fitting.
    calibration=X[rng.choice(cand,min(15000,len(cand)),replace=False)]
    mean=calibration.mean(0);std=np.maximum(calibration.std(0),1.e-5)
    arrays={k:np.clip((X[id]-mean)/std,-8,8).astype('float32') for k,id in {'support':support,'candidate':cand,'eval':ev}.items()}
    labs={'support':yy[support].astype('int64'),'eval':yy[ev].astype('int64')}
    ids={'support':support,'candidate':cand,'eval':ev}
    return arrays,labs,ids,{'class_ids':top,'n_classes':len(top),'label_disjoint':True,'scene_disjoint':True,'selected_class_rule':'top original label frequency on training scenes only','normalization_sha':sh(np.concatenate([mean,std]))}

def make_net(n_features,n_classes):
    import torch.nn as nn
    # More robust than single-layer classifier while staying computationally practical.
    return nn.Sequential(nn.Linear(n_features,256),nn.LayerNorm(256),nn.GELU(),nn.Linear(256,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.15),nn.Linear(128,n_classes))

def setseed(seed):
    import torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def warmup(arrays,labels,seed,args,out):
    import torch
    import torch.nn.functional as F
    from torch import nn
    if out.exists():return
    setseed(seed)
    device='cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    X=torch.as_tensor(arrays['support'],dtype=torch.float32,device=device)
    y=torch.as_tensor(labels['support'],dtype=torch.long,device=device)
    net=make_net(X.shape[1],int(y.max())+1).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=1.e-4)
    losses=[]
    for epoch in range(args.warmup_epochs):
        net.train();opt.zero_grad(set_to_none=True)
        # Weak perturbation, support supervision only.
        logits=net(X + .015*torch.randn_like(X))
        loss=F.cross_entropy(logits,y)
        loss.backward();opt.step()
        if (epoch+1)%25==0:losses.append(float(loss.detach().cpu()))
    out.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'state_dict':net.cpu().state_dict(),'features':X.shape[1],'classes':int(y.max())+1,'seed':seed,'warmup_losses':losses},out)

def infer(net,x,device,batch=2048):
    import torch
    out=[];net.eval()
    with torch.no_grad():
        for i in range(0,len(x),batch):
            xt=torch.as_tensor(x[i:i+batch],device=device,dtype=torch.float32)
            out.append(torch.softmax(net(xt),dim=1).cpu().numpy())
    return np.concatenate(out)

def select_claims(prob,ids,args):
    """Classwise weak-view teacher probabilities induce overlapping class claims.
    They are not the original dual-modality PGPL gates. Identical probabilities
    and eligibility are reused by all policies.
    """
    N,K=prob.shape
    # fixed percentile across all methods; calibrated from unlabeled candidate scores only
    thresholds=np.quantile(prob,args.claim_quantile,axis=0)
    eligibility=prob>=thresholds[None,:]
    # Preserve a small probability floor unless the class has no claims.
    eligibility &= prob>=args.prob_floor
    for k in range(K):
        if eligibility[:,k].sum()<args.min_claims:
            eligible_order=np.lexsort((ids,-prob[:,k]))
            eligibility[eligible_order[:min(N,args.min_claims)],k]=True
    score=-np.log(np.maximum(prob,1.e-7))
    nclaims=eligibility.sum(1)
    owner=np.argmin(np.where(eligibility,score,np.inf),axis=1)
    owner[nclaims==0]=-1
    ar=np.arange(N)
    def take(mask,k,count):
        subs=ar[mask]
        if not len(subs) or count<=0:return np.empty(0,dtype='int64')
        return subs[np.lexsort((ids[subs],score[subs,k]))[:count]]
    policies={}
    pre=np.full(N,-1,dtype='int16')
    for k in range(K):
        take_ids=take(owner==k,k,int(np.ceil(args.rho*np.sum(owner==k))))
        pre[take_ids]=k
    policies['competitive']=pre
    independent=np.full(N,-1,dtype='int16')
    admitted=np.zeros((N,K),dtype=bool)
    for k in range(K):
        chosen=take(eligibility[:,k],k,int(np.ceil(args.rho*np.sum(eligibility[:,k]))))
        independent[chosen]=k;admitted[chosen,k]=True
    policies['independent']=independent
    post=np.full(N,-1,dtype='int16');mask=admitted.any(1)
    post[mask]=np.argmin(np.where(admitted[mask],score[mask],np.inf),axis=1)
    policies['post_admission']=post
    easy=np.full(N,-1,dtype='int16')
    for k in range(K):
        quota=int(np.ceil(args.rho*np.sum(owner==k)))
        chosen=take((owner==k)&(nclaims==1),k,quota)
        if len(chosen)<quota:
            chosen=np.concatenate([chosen,take((owner==k)&(nclaims>1),k,quota-len(chosen))])
        easy[chosen]=k
    policies['uncontested_first']=easy
    # Strict removal-only counterfactual: discard every multi-claimed candidate,
    # then admit up to the ORIGINAL per-class quota from single-claimed instances.
    # Never backfill from contested instances. Differs from uncontested_first.
    strict=np.full(N,-1,dtype='int16')
    for k in range(K):
        orig_quota=int(np.ceil(args.rho*np.sum(eligibility[:,k])))
        chosen=take(eligibility[:,k] & (nclaims==1),k,orig_quota)
        strict[chosen]=k
    policies['strict_removal_only']=strict
    # Unmodified one-label high-confidence FixMatch-style selector, different budget by design.
    base=np.full(N,-1,dtype='int16')
    confidence=prob.max(1);keep=confidence>=args.fixmatch_threshold
    base[keep]=prob[keep].argmax(1)
    policies['vanilla_fixmatch']=base
    diag={'claimed_n':int(np.sum(nclaims>0)),'multi_claim_n':int(np.sum(nclaims>1)),'overlap_rate':float(np.sum(nclaims>1)/max(1,np.sum(nclaims>0))), 'threshold_per_class':thresholds.tolist(), 'pool_counts':{m:{'n_pseudo':int((p>=0).sum()),'class_counts':[int(np.sum(p==k)) for k in range(K)],'sha256':sh(np.column_stack((ids[p>=0],p[p>=0])))} for m,p in policies.items()}}
    return policies,diag

def evaluate(net,arrays,labels,device):
    p=infer(net,arrays['eval'],device);pred=p.argmax(1);y=labels['eval'];K=p.shape[1]
    oa=100*float(np.mean(y==pred))
    aa=100*float(np.mean([np.mean(pred[y==k]==k) for k in range(K) if np.any(y==k)]))
    cm=np.bincount(y*K+pred,minlength=K*K).reshape(K,K)
    marg=cm.sum(1);margp=cm.sum(0);chance=float((marg*margp).sum())/float(cm.sum()**2)
    kappa=float((oa/100-chance)/(1-chance)) if chance<1 else float('nan')
    return {'OA':oa,'AA':aa,'kappa':kappa,'n_eval':len(y),'per_class_recall':[float(np.mean(pred[y==k]==k)) if np.any(y==k) else None for k in range(K)]}

def train_run(arrays,labels,ids,args,split,seed,method,checkpoint,out):
    import torch
    import torch.nn.functional as F
    if (out/'metrics.json').exists():return json.loads((out/'metrics.json').read_text())
    setseed(seed);torch.set_num_threads(min(8,os.cpu_count() or 2))
    dev='cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
    net=make_net(ck['features'],ck['classes']).to(dev);net.load_state_dict(ck['state_dict'])
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr*.5,weight_decay=1.e-4)
    cand=np.asarray(arrays['candidate']);sX=torch.as_tensor(arrays['support'],device=dev);sy=torch.as_tensor(labels['support'],device=dev)
    audit=[];history=[];rng=np.random.default_rng(seed+split+1390)
    selected=np.full(len(cand),-1,dtype='int16');all_counts=[]
    start=time.time()
    for epoch in range(args.ssl_epochs):
        if epoch%args.refresh_interval==0:
            # Policy-specific model updates lead to different later probabilities;
            # at initial refresh all methods share the same checkpoint.
            p=infer(net,cand,dev)
            pools,diag=select_claims(p,ids['candidate'],args)
            selected=pools[method]
            good=np.flatnonzero(selected>=0)
            audit.append({'epoch':epoch,'policy':method,'selected_count':int(len(good)),'selection_sha':diag['pool_counts'][method]['sha256'],'claim_overlap_rate':diag['overlap_rate'],'candidate_hash':sh(ids['candidate']), 'counts':diag['pool_counts'][method]['class_counts']})
            all_counts.append(int(len(good)))
        net.train();losses=[]
        for step in range(args.steps_per_epoch):
            sample=torch.randint(len(sX),(min(args.batch_l,max(1,len(sX)*2)),),device=dev)
            lx=sX[sample];ly=sy[sample]
            sup=F.cross_entropy(net(lx + .025*torch.randn_like(lx)),ly)
            loss=sup
            if len(good):
                idx=rng.choice(good,size=min(args.batch_u,len(good)),replace=True)
                raw=torch.as_tensor(cand[idx],device=dev,dtype=torch.float32)
                # Weak view for model confidence, strong view for consistency loss.
                with torch.no_grad():
                    net.eval();weak=torch.softmax(net(raw+.015*torch.randn_like(raw)),dim=1);net.train()
                assigned=torch.as_tensor(selected[idx].astype('int64'),device=dev)
                p_assigned=weak.gather(1,assigned[:,None]).squeeze(1)
                keep=(p_assigned>=args.min_teacher_agreement).float()
                mask=(torch.rand_like(raw)>.1).float()
                strong=(raw+.1*torch.randn_like(raw))*mask
                uloss=F.cross_entropy(net(strong),assigned,reduction='none')
                uloss=(uloss*keep).sum()/torch.clamp(keep.sum(),min=1)
                loss=loss+args.lambda_u*uloss
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step()
            losses.append(float(loss.detach().cpu()))
        if (epoch+1)%max(10,args.ssl_epochs//10)==0:
            history.append({'epoch':epoch+1,'loss':float(np.mean(losses)),'n_pseudo':int(len(good))})
    metrics=evaluate(net,arrays,labels,dev)
    metrics.update({'dataset':args.dataset,'split':split,'model_seed':seed,'method':method,'initial_pseudo':audit[0]['selected_count'],'final_pseudo':audit[-1]['selected_count'],'mean_selected':float(np.mean(all_counts)),'training_seconds':round(time.time()-start,1),'framework':'FixMatch-style weak/strong consistency + class-claim admission, independent adapter, not original Google FixMatch','label_hidden_candidates':True})
    out.mkdir(parents=True,exist_ok=True)
    writej(out/'metrics.json',metrics);writej(out/'selection_audit.json',audit);writej(out/'history.json',history)
    show('  RESULT',args.dataset,split,seed,method,'OA',round(metrics['OA'],3),'AA',round(metrics['AA'],3))
    return metrics

def summarize(out):
    import scipy.stats as stats
    rows=[]
    for p in out.glob('*/split_*/model_*/**/metrics.json'):
        rows.append(json.loads(p.read_text()))
    if not rows:raise RuntimeError('No completed runs')
    rows.sort(key=lambda r:(r['dataset'],r['split'],r['model_seed'],r['method']))
    savecsv(out/'all_runs.csv',[{k:v for k,v in r.items() if k!='per_class_recall'} for r in rows])
    results=[]
    for dataset in sorted(set(r['dataset'] for r in rows)):
        subset=[r for r in rows if r['dataset']==dataset]
        for method in METHODS:
            v=[r['OA'] for r in subset if r['method']==method]
            if v:results.append({'dataset':dataset,'method':method,'n_runs':len(v),'mean_OA':float(np.mean(v))})
        comp={(r['split'],r['model_seed']):r['OA'] for r in subset if r['method']=='competitive'}
        for method in METHODS:
            if method=='competitive':continue
            base={(r['split'],r['model_seed']):r['OA'] for r in subset if r['method']==method}
            common=sorted(set(comp)&set(base))
            sp=sorted(set(i for i,_ in common))
            paired=np.asarray([np.mean([comp[(s,seed)]-base[(s,seed)] for ss,seed in common if ss==s]) for s in sp]) if sp else np.array([])
            if len(paired)>1:
                err=float(stats.t.ppf(.975,len(paired)-1)*stats.sem(paired)); ci=[float(np.mean(paired)-err),float(np.mean(paired)+err)]
            else:ci=None
            results.append({'dataset':dataset,'comparison':'competitive minus '+method,'n_paired_support_splits':len(sp),'paired_model_runs':len(common),'mean_delta_OA_pp':float(paired.mean()) if len(paired) else None,'CI95_over_splits':ci,'positive_splits':int((paired>0).sum())})
    writej(out/'analysis.json',results)
    return len(rows),results

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--project',default='.')
    a.add_argument('--dataset',default='both',choices=('both','BerlinHSISAR','NYUv2_RGBD'))
    a.add_argument('--validate-only',action='store_true')
    a.add_argument('--cpu',action='store_true')
    a.add_argument('--shots',type=int,default=5)
    a.add_argument('--candidates',type=int,default=30000)
    a.add_argument('--eval-pixels',type=int,default=8000)
    a.add_argument('--nyu-grid',type=int,default=18)
    a.add_argument('--nyu-classes',type=int,default=8)
    a.add_argument('--warmup-epochs',type=int,default=100)
    a.add_argument('--ssl-epochs',type=int,default=200)
    a.add_argument('--steps-per-epoch',type=int,default=12)
    a.add_argument('--refresh-interval',type=int,default=20)
    a.add_argument('--lr',type=float,default=0.001)
    a.add_argument('--batch-l',type=int,default=64)
    a.add_argument('--batch-u',type=int,default=128)
    a.add_argument('--lambda-u',type=float,default=.75)
    a.add_argument('--min-teacher-agreement',type=float,default=.05)
    a.add_argument('--claim-quantile',type=float,default=.68)
    a.add_argument('--prob-floor',type=float,default=.025)
    a.add_argument('--min-claims',type=int,default=100)
    a.add_argument('--rho',type=float,default=.10)
    a.add_argument('--fixmatch-threshold',type=float,default=.85)
    a.add_argument('--splits',nargs='+',type=int,default=SPLITS)
    a.add_argument('--model-seeds',nargs='+',type=int,default=SEEDS)
    a.add_argument('--methods',nargs='+',choices=METHODS,default=METHODS)
    args=a.parse_args()
    project=Path(args.project).resolve();out=project/'study_2027'/'remaining_experiments'/'results'
    datasets=['BerlinHSISAR','NYUv2_RGBD'] if args.dataset=='both' else [args.dataset]
    if not args.validate_only:
        import torch
        show('Torch:',torch.__version__,'CUDA:',torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
    for name in datasets:
        args.dataset=name;show('\n========= ',name,'=========')
        data=load_berlin(project,args) if name=='BerlinHSISAR' else load_nyu(project,args)
        for split in (args.splits[:1] if args.validate_only else args.splits):
            arrays,labels,ids,meta=build_split(project,name,data,args,split)
            if not len(np.intersect1d(ids['support'],ids['eval']))==0:raise RuntimeError('Support/evaluation leak')
            if len(set(np.unique(labels['support'])))!=meta['n_classes']:raise ValueError('Support label remapping is incomplete')
            show('  split',split,'support',len(ids['support']),'candidate',len(ids['candidate']),'eval',len(ids['eval']),'features',arrays['support'].shape[1],'classes',meta['n_classes'])
            if args.validate_only:continue
            audit_base=out/name/f'split_{split}'
            writej(audit_base/'protocol.json',{'meta':meta,'configuration':vars(args),'support_sha':sh(ids['support']),'candidate_sha':sh(ids['candidate']),'eval_sha':sh(ids['eval']),'support_labels_sha':sh(labels['support']),'statement':'Test labels never enter pseudo-label selection or model fitting. Model warm-up is shared per split/seed across policies.'})
            for seed in args.model_seeds:
                warmfile=project/'study_2027'/'remaining_experiments'/'warmup'/name/f'split_{split}'/f'model_{seed}.pt'
                warmup(arrays,labels,seed,args,warmfile)
                for method in args.methods:
                    here=audit_base/f'model_{seed}'/method
                    if (here/'metrics.json').exists():
                        show('  SKIP',name,split,seed,method);continue
                    train_run(arrays,labels,ids,args,split,seed,method,warmfile,here)
            done,results=summarize(out)
            show('TOTAL COMPLETED:',done,'of maximum 150; intermediate report saved.')
    if not args.validate_only:
        done,results=summarize(out)
        show('DONE',done,'training runs.',out)

if __name__=='__main__':main()
