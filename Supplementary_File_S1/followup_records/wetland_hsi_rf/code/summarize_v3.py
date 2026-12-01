from pathlib import Path
import argparse,csv,json
p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args()
root=Path(a.root);results=[];records=[]
for file in sorted(root.glob('*/summary.json')):
    s=json.loads(file.read_text(encoding='utf-8'))
    records.append((file.parent.name,s))
    for method,info in s.get('paired_contrasts',{}).items():
        results.append(dict(run=file.parent.name,baseline=method,mean_OA_difference=info['mean_OA_difference'],
            positive_splits=info['positive_splits'],n_splits=info['n_independent_splits'],
            ci_lower=info['t_95_CI'][0] if info['t_95_CI'] else '',
            ci_upper=info['t_95_CI'][1] if info['t_95_CI'] else '',
            paired_differences=str(info['paired_by_split'])))
if results:
    with (root/'ALL_CONTRASTS.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
lines=['# Wetland V3 combined audit','','All results are exploratory HSI-only Random Forest results, not the original HSI-LiDAR PGPL model.','',
 'The proposed-derived class-count controls are **diagnostic**. They are not deployable baselines and cannot establish a uniquely beneficial assignment operator.','',
 '| Run | Comparator | Proposed minus comparator OA (pp) | Positive splits | 95% CI |','|---|---|---:|---:|---|']
for r in results:
    lines.append(f"| {r['run']} | {r['baseline']} | {r['mean_OA_difference']:+.3f} | {r['positive_splits']}/{r['n_splits']} | [{r['ci_lower']}, {r['ci_upper']}] |")
lines.extend(['','## Data-integrity and pool-identity audit',''])
for name,s in records:
    flags=s.get('audit_flags',{})
    lines.append(f'### {name}')
    lines.append(f"- Evaluation and candidates disjoint: {flags.get('all_eval_candidate_disjoint')}")
    lines.append(f"- Evaluation and support disjoint: {flags.get('all_eval_support_disjoint')}")
    lines.append(f"- Matched controls exactly reproducing the proposed pool across splits: {flags.get('class_matched_same_as_proposed_splits')}")
    lines.append(f"- Infeasible controls: {flags.get('infeasible_controls')}")
    lines.append('')
lines.extend(['## Scientific interpretation','',
 'Compare paired downstream OA and AA, not just pseudo-label purity. Check whether any count-matched control actually differs from the proposed selected pixel-label pairs.',
 'Pixel-holdout and spatial-tile-holdout findings are separate protocols and must not be pooled as independent replications.',
 'Both same-scene protocols can still share acquisition-specific characteristics. Neither establishes cross-location generalization.',
 'All candidate scores use training support labels and raw HSI features only. Ground-truth labels are used to define held-out evaluation regions and, retrospectively, to audit known candidate labels.',
 'The spatial-tile protocol holds out whole tiles with a buffer; this is not the original released cross-scene protocol.',
 'Avoid claiming that the best-performing control proves causality unless the matched pool identities support the mechanism.'])
(root/'ALL_RESULTS_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print('Wrote',root/'ALL_RESULTS_REPORT.md');print('Wrote',root/'ALL_CONTRASTS.csv')
