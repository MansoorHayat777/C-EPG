"""Matched end-to-end PGPL profiler. Samples nvidia-smi during two full runs.
No source modifications. Global GPU samples cannot be attributed if other jobs run.
"""
import argparse,csv,json,os,subprocess,sys,time,shutil,datetime
from pathlib import Path

def command(args,method,label,dry=False):
    cmd=[sys.executable,'-u','main_epg.py','--dataset','MUUFL',
         '--epg-topk','0.10','--epg-selector',method,'--random-seed','2026',
         '--skip-full-inference','--skip-visualization','--study-run',
         '--experiment',label]
    if args.seeds_path:cmd+=['--seeds-path',args.seeds_path]
    if args.candidate_mask:cmd+=['--candidate-mask',args.candidate_mask]
    if dry:cmd.append('--dry-run')
    return cmd

def query_nvidia():
    if not shutil.which('nvidia-smi'):return None
    try:
        p=subprocess.run(['nvidia-smi','--query-gpu=memory.used,memory.total,utilization.gpu',
          '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=8)
        if p.returncode: return {'error':p.stderr[:200]}
        parts=p.stdout.strip().splitlines()[0].split(',')
        return {'gpu_used_MiB':float(parts[0]),'gpu_total_MiB':float(parts[1]),'gpu_util_percent':float(parts[2])}
    except Exception as e:return {'error':str(e)}

def profile(cmd,folder,interval):
    folder.mkdir(parents=True,exist_ok=True)
    begin=time.perf_counter();rows=[]
    log=folder/'console.log'
    try:
        with log.open('w',encoding='utf-8',errors='replace') as output:
            p=subprocess.Popen(cmd,stdout=output,stderr=subprocess.STDOUT)
            pid=p.pid
            try: import psutil
            except ImportError:psutil=None
            while p.poll() is None:
                stamp=time.perf_counter()-begin
                data=query_nvidia() or {}
                row={'elapsed_sec':round(stamp,2),'pid':pid,**data}
                if psutil:
                    try:
                        proc=psutil.Process(pid)
                        family=[proc]+proc.children(recursive=True)
                        row['cpu_rss_MiB']=sum(q.memory_info().rss for q in family if q.is_running())/(1024**2)
                    except Exception:pass
                rows.append(row)
                time.sleep(interval)
            code=p.wait()
    except KeyboardInterrupt:
        if 'p' in locals() and p.poll() is None:p.terminate()
        raise
    duration=time.perf_counter()-begin
    if rows:
        fields=sorted({k for r in rows for k in r})
        with (folder/'samples.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    record={'command':cmd,'return_code':code,'duration_sec':duration,'sample_count':len(rows),
            'peak_system_gpu_used_MiB':max((x.get('gpu_used_MiB',0) for x in rows),default=None),
            'mean_system_gpu_util_percent':sum(x.get('gpu_util_percent',0) for x in rows)/max(1,len(rows)),
            'peak_process_tree_cpu_rss_MiB':max((x.get('cpu_rss_MiB',0) for x in rows),default=None),
            'gpu_scope':'SYSTEM-WIDE NVIDIA DEVICE, not per-process allocation. Contaminated by simultaneous GPU jobs.',
            'gpu_profile_valid':any('gpu_used_MiB' in x for x in rows)}
    (folder/'result.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    return record

def main():
    a=argparse.ArgumentParser();a.add_argument('--out',default='study_2027/final_checks/profile')
    a.add_argument('--interval',type=float,default=1.0)
    a.add_argument('--seeds-path',default=None);a.add_argument('--candidate-mask',default='submitted_gt')
    a.add_argument('--dry-only',action='store_true')
    args=a.parse_args()
    folder=Path(args.out);folder.mkdir(parents=True,exist_ok=True)
    if not Path('main_epg.py').exists():raise SystemExit('Run from the PGPL project root.')
    configs=[('independent','final_profile_independent_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')),
             ('pre_admission_competitive','final_profile_competitive_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))]
    results={}
    for method,name in configs:
        pre=command(args,method,name,True)
        print('PREFLIGHT:',method,flush=True)
        r=subprocess.run(pre,capture_output=True,text=True)
        (folder/(method+'_dryrun.txt')).write_text(r.stdout+'\n'+r.stderr,encoding='utf-8')
        if r.returncode!=0:
            raise SystemExit(f'Dry-run failed for {method}. Read {folder / (method+"_dryrun.txt")}')
    if args.dry_only:
        print('DRY-RUN VERIFIED. No training launched.');return
    for method,name in configs:
        print('FULL TRAINING / PROFILE:',method,'see',folder/method/'console.log',flush=True)
        r=profile(command(args,method,name),folder/method,max(0.5,args.interval));results[method]=r
        if r['return_code']!=0:
            print('FAILED; see console.log. Do not infer runtime overhead from incomplete runs.',flush=True)
            break
    if len(results)==2 and all(v['return_code']==0 for v in results.values()):
        ind=results['independent']['duration_sec'];com=results['pre_admission_competitive']['duration_sec']
        results['comparison']={'end_to_end_runtime_ratio':com/ind,'end_to_end_runtime_delta_percent':100*(com/ind-1),
            'warning':'Single training seed per method. CPU/GPU context and caching may affect timings. Do not infer statistical significance.'}
    (folder/'profile_summary.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print('PROFILE FINISHED:',folder/'profile_summary.json',flush=True)

if __name__=='__main__':main()
