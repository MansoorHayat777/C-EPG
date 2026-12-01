"""Sequential, reproducible Houston 2018 control experiments, resumable.
Uses previously verified Houston 2018 processed-data PILOT splits and full PGPL training.
No heldout labels are used to construct pseudo-labels. No official benchmark claim.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,os,random,subprocess,sys,time
from pathlib import Path
import numpy as np
from scipy.io import loadmat

ROOT=Path.cwd()
OUT=ROOT/'study_2027'/'houston2018_replication_20261110'
BASE=ROOT/'data'/'_incoming'/'houston2018'/'ssmae_dcmnet_data'/'data'/'Houston2018'
PILOT=ROOT/'study_2027'/'houston2018_pilot'
METHOD_FLAGS={
 'independent':[],
 'competitive':['--epg-competitive'],
 'post_admission_min_score':['--houston-control-policy','post_admission_min_score'],
 'class_count_matched':['--houston-control-policy','class_count_matched'],
 'uncontested_first_matched':['--houston-control-policy','uncontested_first_matched']
}
SPLITS=(42,123,2021,3407,9999)
MODEL_SEEDS=(2026,1337,3407)

def digest(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for blk in iter(lambda:f.read(1048576),b''):h.update(blk)
 return h.hexdigest()

def prepare():
 OUT.mkdir(parents=True,exist_ok=True)
 for f in ['indices.npz','protocol.json']:
  if not (PILOT/f).exists():raise RuntimeError(f'Missing {PILOT/f}')
 if not BASE.exists():raise RuntimeError(f'Missing {BASE}')
 for p in ['epg_module.py','main_epg.py','train_epg.py','dataset_epg.py']:
  if not (ROOT/p).is_file():raise RuntimeError(f'Missing {p}')
 protocol=json.loads((PILOT/'protocol.json').read_text())
 with np.load(PILOT/'indices.npz') as obj:
  train=np.asarray(obj['train'],dtype=np.int32)
  eval_=np.asarray(obj['test_sample'],dtype=np.int32)
 if len(train)!=protocol['train_count'] or len(eval_)!=protocol['fixed_test_sample']:
  raise RuntimeError('Houston2018 train/eval protocol counts changed')
 if hashlib.sha256(train.tobytes()).hexdigest()!=protocol['train_index_sha256']:
  raise RuntimeError('Training coordinate hash mismatch')
 if hashlib.sha256(eval_.tobytes()).hexdigest()!=protocol['test_subset_sha256']:
  raise RuntimeError('Evaluation coordinate hash mismatch')
 gt=loadmat(BASE/'houston_gt.mat',variable_names=['houston_gt'])['houston_gt']
 if len(set(map(tuple,train)).intersection(map(tuple,eval_))):
  raise RuntimeError('Train/evaluation coordinate overlap')
 labels=gt[train[:,0],train[:,1]]
 generated=[]
 for seed in SPLITS:
  p=PILOT/f'seeds_s{seed}.json'
  if p.exists():
   # Existing pilot seed files are authoritative and not overwritten
   data=json.loads(p.read_text())
  else:
   rng=random.Random(seed)
   data={f'class_{k}':rng.sample(train[labels==k].tolist(),2) for k in range(1,21)}
   p.write_text(json.dumps(data,indent=2),encoding='utf-8')
   generated.append(str(p))
  for k,v in data.items():
   for rr,cc in v:
    if gt[rr,cc]!=int(k.split('_')[1]):raise RuntimeError('Invalid support label '+k)
 (OUT/'protocol_lock.json').write_text(json.dumps({'parent_protocol':protocol,
   'train_and_test_hash_verified':True,'split_seeds':SPLITS,
   'model_seeds':MODEL_SEEDS,'policies':list(METHOD_FLAGS),
   'source_sha256':{n:digest(ROOT/n) for n in ['epg_module.py','main_epg.py','train_epg.py','dataset_epg.py']},
   'generated_seed_files':generated,'status':'EXPLORATORY processed-data protocol',
   'limitation':'Fixed sampled evaluation; 9x9 patches can share spatial context across index splits; not official Houston2018 benchmark'},indent=2),encoding='utf-8')
 print('PREFLIGHT OK:',len(train),'train candidates,',len(eval_),'fixed evaluation pixels')

def command(split,ms,method):
 tag=f'h18rep_20261110_s{split}_m{ms}_{method}'
 cmd=[sys.executable,'main_epg.py','--dataset','Houston2018Pilot','--patch-size','9',
      '--random-seed',str(ms),'--seeds-path',str(PILOT/f'seeds_s{split}.json'),
      '--strict-inductive','--skip-full-inference','--skip-visualization','--experiment',tag]
 return tag,cmd+METHOD_FLAGS[method]

def analyze():
 records=[]
 for split in SPLITS:
  for ms in MODEL_SEEDS:
   for method in METHOD_FLAGS:
    tag,_=command(split,ms,method)
    p=ROOT/'results'/'experiments'/tag/'Houston2018Pilot'/'summary.json'
    if not p.exists():continue
    try:
     metric=json.loads(p.read_text())
     if 'oa' not in metric or 'aa' not in metric:continue
     records.append({'split':split,'model_seed':ms,'method':method,
                     'OA':float(metric['oa'])*100,'AA':float(metric['aa'])*100,
                     'tag':tag})
    except Exception:continue
 OUT.mkdir(parents=True,exist_ok=True)
 with open(OUT/'all_completed_runs.csv','w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=['split','model_seed','method','OA','AA','tag']);w.writeheader();w.writerows(records)
 summary={'completed_runs':len(records),'expected_runs':len(SPLITS)*len(MODEL_SEEDS)*len(METHOD_FLAGS),
          'methods':list(METHOD_FLAGS),'note':'Model seeds averaged within split; five support splits share one fixed sampled evaluation set.'}
 contrasts={}
 for reference in METHOD_FLAGS:
  if reference=='competitive':continue
  differences=[]
  for split in SPLITS:
   per=[]
   for ms in MODEL_SEEDS:
    a=next((r for r in records if r['split']==split and r['model_seed']==ms and r['method']=='competitive'),None)
    b=next((r for r in records if r['split']==split and r['model_seed']==ms and r['method']==reference),None)
    if a and b:per.append(a['OA']-b['OA'])
   if len(per)==len(MODEL_SEEDS):differences.append({'split':split,'OA_delta_pp':sum(per)/len(per)})
  if differences:
   vals=np.array([d['OA_delta_pp'] for d in differences])
   contrasts[reference]={'n_complete_split_means':len(vals),'mean_OA_delta_pp':float(vals.mean()),
                         'positive_splits':int((vals>0).sum()),'per_split':differences}
   if len(vals)>=2:
    from scipy.stats import t
    e=t.ppf(0.975,len(vals)-1)*vals.std(ddof=1)/np.sqrt(len(vals))
    contrasts[reference]['t95_CI_pp']=[float(vals.mean()-e),float(vals.mean()+e)]
 summary['contrasts_vs_competitive']=contrasts
 (OUT/'analysis.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
 print('ANALYSIS:',json.dumps(summary,indent=2))

def run(args):
 prepare()
 env=os.environ.copy()
 env['PGPL_HOUSTON2018_DATA_DIR']=str(BASE.resolve())
 env['PGPL_HOUSTON2018_PILOT_DIR']=str(PILOT.resolve())
 env['PYTHONUNBUFFERED']='1'
 if (ROOT/'study_2027'/'DEFER_NEW_JOBS').exists():raise RuntimeError('DEFER_NEW_JOBS present')
 all_commands=[command(split,ms,method) for split in SPLITS for ms in MODEL_SEEDS for method in METHOD_FLAGS]
 if args.dry_run:
  all_commands=all_commands[:2]+[command(42,2026,'post_admission_min_score'),command(42,2026,'class_count_matched')]
  for tag,cmd in all_commands:
   p=subprocess.run(cmd+['--dry-run'],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
   if p.returncode:raise RuntimeError(f'DRY-RUN FAILED: {tag}\n{p.stdout[-5000:]}')
   print('DRY-RUN OK',tag)
  print('No training started.')
  return
 logs=OUT/'logs';logs.mkdir(exist_ok=True)
 for i,(tag,cmd) in enumerate(all_commands,1):
  target=ROOT/'results'/'experiments'/tag/'Houston2018Pilot'/'summary.json'
  if target.exists():
   try:
    m=json.loads(target.read_text());assert 'oa' in m and 'aa' in m
    print(f'[{i}/{len(all_commands)}] SKIP completed {tag}',flush=True)
    continue
   except Exception:pass
  print(f'[{i}/{len(all_commands)}] START {tag}',flush=True)
  with open(logs/(tag+'.log'),'w',encoding='utf-8',errors='replace') as f:
   rc=subprocess.run(cmd,env=env,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT).returncode
  if rc or not target.exists():
   analyze()
   raise RuntimeError(f'FAILED {tag} (exit {rc}); see {logs/(tag+".log")}')
  print('COMPLETED',tag,flush=True)
  analyze()
 print('ALL COMPLETE. Results:',OUT)

if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--dry-run',action='store_true')
 p.add_argument('--analyze-only',action='store_true')
 a=p.parse_args()
 if a.analyze_only:analyze()
 else:run(a)

