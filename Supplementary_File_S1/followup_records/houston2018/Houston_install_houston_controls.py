"""Add Houston 2018 selection policies to the existing PGPL selector.
Backs up source files and fails closed if expected anchor text is missing.
This never changes datasets or existing training outputs.
"""
from pathlib import Path
import argparse,hashlib,json,shutil

ROOT=Path.cwd()

def patch_file(file, func):
    p=ROOT/file
    if not p.is_file(): raise RuntimeError(f'Missing source: {p}')
    original=p.read_text(encoding='utf-8')
    updated=func(original)
    if updated==original:
        print('Already patched:',p)
        return
    compile(updated,str(p),'exec')
    b=ROOT/'study_2027'/'backups_houston2018_controls'/file
    b.parent.mkdir(parents=True,exist_ok=True)
    if not b.exists(): b.write_text(original,encoding='utf-8')
    p.write_text(updated,encoding='utf-8')
    print('Patched',file,'backup',b)

def module_patch(s):
    if 'houston_control_policy=None' in s:return s
    signature='    quota_competitive_assignment=False,\n    selection_mask_path='
    if s.count(signature)!=1:raise RuntimeError('Unexpected EPG function signature')
    s=s.replace(signature,'    quota_competitive_assignment=False,\n    houston_control_policy=None,\n    selection_mask_path=',1)
    anchor='    quota_candidates = {}\n'
    if s.count(anchor)!=1:raise RuntimeError('Unexpected quota candidates')
    s=s.replace(anchor, anchor+'''    # Houston controls retain eligible per-class candidates and their ORIGINAL
    # reliability costs. No GT labels are consulted to choose pseudo-labels.
    h2018_candidates = {}
    if houston_control_policy not in (None, 'post_admission_min_score',
                                     'class_count_matched', 'uncontested_first_matched'):
        raise ValueError('Unknown Houston control policy')
''',1)
    anchor='        if quota_competitive_assignment:\n            candidate_coords = all_coords[candidate_local_indices]'
    if s.count(anchor)!=1:raise RuntimeError('Unexpected class candidate block')
    s=s.replace(anchor,'''        if houston_control_policy is not None:
            candidate_coords = all_coords[candidate_local_indices].astype(np.int32, copy=False)
            candidate_scores = score[candidate_local_indices].astype(np.float64, copy=False)
            ordered = np.argsort(candidate_scores, kind='stable')
            h2018_candidates[class_id] = (candidate_coords[ordered], candidate_scores[ordered])
            selected_per_class[class_id] = 0
            print(f"\\n{class_key}: {len(candidate_coords)} eligible for Houston control")
            continue

'''+anchor,1)
    anchor='    if quota_competitive_assignment:\n        # Each class keeps the same Top-K quota'
    if s.count(anchor)!=1:raise RuntimeError('Unexpected post loop selector')
    s=s.replace(anchor,'''    if houston_control_policy is not None:
        # Replicate original competitive ownership strictly from the eligibility
        # graph to derive *diagnostic* class quotas for count-matched controls.
        owner_cost = np.full((H, W), np.inf, dtype=np.float64)
        owner_label = np.zeros((H, W), dtype=np.int32)
        claim_count = np.zeros((H, W), dtype=np.uint8)
        for cid, (coords, scores) in h2018_candidates.items():
            rr, cc = coords[:, 0], coords[:, 1]
            claim_count[rr, cc] += 1
            better = scores < owner_cost[rr, cc]
            owner_cost[rr[better], cc[better]] = scores[better]
            owner_label[rr[better], cc[better]] = cid
        def quota(n):
            if n <= 0:return 0
            if 0 < topk_per_class < 1:
                return min(n, max(1, int(np.ceil(n * topk_per_class))))
            return min(n, int(topk_per_class))
        owned_quotas = {cid: quota(int(np.count_nonzero(owner_label == cid)))
                        for cid in h2018_candidates}
        # Diagnostics saved beside selection labels, not using hidden labels.
        diag = {'policy':houston_control_policy,
                'classes':len(h2018_candidates),
                'unique_candidate_pixels':int(np.count_nonzero(claim_count)),
                'overlapping_candidate_pixels':int(np.count_nonzero(claim_count > 1)),
                'owned_quotas':{str(k):int(v) for k,v in owned_quotas.items()}}
        offers = []
        if houston_control_policy == 'post_admission_min_score':
            # Independently admit Top-K per class, then resolve duplicate pixels
            # to their lowest original reliability cost. NO backfill.
            for cid,(coords,scores) in h2018_candidates.items():
                for (r,c), cost in zip(coords[:quota(len(coords))],scores[:quota(len(coords))]):
                    offers.append((float(cost),int(cid),int(r),int(c)))
        else:
            # These two controls use PRE-derived class counts only as a
            # diagnostic intervention, not a deployable baseline.
            for cid,(coords,scores) in h2018_candidates.items():
                if houston_control_policy == 'uncontested_first_matched':
                    uncontested = claim_count[coords[:,0], coords[:,1]] == 1
                    order = np.lexsort((scores, ~uncontested))
                    coords,scores=coords[order],scores[order]
                for (r,c),cost in zip(coords,scores):
                    offers.append((float(cost),int(cid),int(r),int(c)))
        taken = np.zeros((H,W),dtype=bool)
        selected_counts = {cid:0 for cid in h2018_candidates}
        if houston_control_policy == 'post_admission_min_score':
            offers.sort(key=lambda e:(e[0],e[1],e[2],e[3]))
            for cost,cid,r,c in offers:
                if taken[r,c]: continue
                taken[r,c]=True
                epg_selection_mask[r,c]=True
                epg_labels[r,c]=cid
                epg_scores[r,c]=cost
                selected_counts[cid]+=1
        else:
            # For matched policies, iterate classes in round-robin sweeps so
            # one large class cannot monopolize all contested candidates.
            byclass={cid:[] for cid in h2018_candidates}
            for offer in offers: byclass[offer[1]].append(offer)
            if houston_control_policy == 'class_count_matched':
                for cid in byclass:byclass[cid].sort(key=lambda e:(e[0],e[2],e[3]))
            pointers={cid:0 for cid in h2018_candidates}
            while True:
                progress=False
                for cid in sorted(h2018_candidates):
                    if selected_counts[cid]>=owned_quotas[cid]:continue
                    arr=byclass[cid]
                    p=pointers[cid]
                    while p<len(arr) and taken[arr[p][2],arr[p][3]]:p+=1
                    pointers[cid]=p
                    if p>=len(arr):continue
                    cost,_,r,c=arr[p]
                    pointers[cid]+=1
                    taken[r,c]=True
                    epg_selection_mask[r,c]=True
                    epg_labels[r,c]=cid
                    epg_scores[r,c]=cost
                    selected_counts[cid]+=1
                    progress=True
                if not progress:break
        for cid,n in selected_counts.items():selected_per_class[cid]=n
        diag['selected_counts']={str(k):int(v) for k,v in selected_counts.items()}
        diag['total_selected']=int(np.count_nonzero(epg_selection_mask))
        if houston_control_policy != 'post_admission_min_score':
            diag['exact_quotas_reached']=all(selected_counts[k]==owned_quotas[k]
                                            for k in owned_quotas)
        if selection_labels_path:
            from pathlib import Path as _HPath
            diag_path=_HPath(selection_labels_path).with_suffix('.control_diagnostics.json')
            diag_path.parent.mkdir(parents=True,exist_ok=True)
            import json as _hjson
            diag_path.write_text(_hjson.dumps(diag,indent=2),encoding='utf-8')
        print('HOUSTON_CONTROL_DIAGNOSTICS:',diag)
    elif quota_competitive_assignment:
        # Each class keeps the same Top-K quota''',1)
    return s

def main_patch(s):
    if "'--houston-control-policy'" in s:return s
    anchor="    parser.add_argument('--epg-competitive', action='store_true',"
    if s.count(anchor)!=1:raise RuntimeError('Unexpected CLI selector options')
    s=s.replace(anchor,'''    parser.add_argument('--houston-control-policy',
                        choices=['post_admission_min_score','class_count_matched','uncontested_first_matched'],
                        default=None, help='Houston 2018 selector controls (not for original submission)')
'''+anchor,1)
    anchor="        quota_competitive_assignment=epg_config.get('quota_competitive_assignment', False),"
    if s.count(anchor)!=1:raise RuntimeError('Unexpected EPG call')
    s=s.replace(anchor,anchor+"\n        houston_control_policy=args.houston_control_policy,",1)
    return s

if __name__=='__main__':
    if not (ROOT/'study_2027'/'houston2018_pilot'/'indices.npz').exists():
        raise SystemExit('Houston pilot not prepared. Run existing Houston pilot first.')
    patch_file('epg_module.py',module_patch)
    patch_file('main_epg.py',main_patch)
    print('Houston selection controls installed successfully')
