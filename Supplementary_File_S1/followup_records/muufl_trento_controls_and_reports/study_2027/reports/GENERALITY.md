# Generality beyond PGPL/EPG: CPU learner swap and generator swap

Pre-registered plan: `study_2027/analysis_plans/GENERALITY_PLAN.md`, sha256 at registration `1ba5e6318c63cb8aca5722a2393dde63bb4daec66979b9bcd011e7581ea4f291` (current file `1ba5e6318c63cb8aca5722a2393dde63bb4daec66979b9bcd011e7581ea4f291`, unchanged).

Scripts: `study_2027/scripts/run_generality_cpu.py` (runner), `study_2027/scripts/analyze_generality.py` (this report). Tables: `study_2027/tables/extensions/GENERALITY_RUNS.csv` (one row per fit), `GENERALITY_PAIRED.csv` (every paired contrast).

## Design

* **Proposed (P)** = `pre_admission_competitive`. **post** = `post_admission_min_score`. **CCMI** = `class_count_matched_independent` (independent pool truncated to P's per-class counts). **Budget controls** = label-blind `budget_{proportional,uniform,uncontested}_independent`.
* **Features** (fixed, unsupervised): every HSI band and LiDAR channel z-scored over all image pixels, concatenated with 5x5 window means (reflect padding).
* **L1** = RandomForest (500 trees, max_features=sqrt, learner seeds 0,1,2; per split the mean over seeds). **L2** = RBF-SVM (C=100, gamma=scale, standardized features). Training = seed pixels + selected pseudo-labelled pixels; metrics on the protocol test mask.
* **E1 learner swap**: the cached EPG pools of every method in 60 cached folders (MUUFL rho 0.05-0.20, Trento and Houston rho 0.05/0.10, MUUFL confirmation, MUUFL/Trento raw-data), plus the three budget controls recomputed in memory with the build_budget_controls.py logic (identical to every cached budget file that exists).
* **E2 generator swap**: an RF (seed 0) trained on seeds only gives p_k(x); class k claims x if p_k(x) >= 2/K, cost 1 - p_k(x); the same selector code (selectors/common.py) and budget-control logic at rho 0.05 and 0.10; then L1 is trained on seeds + selected. Domains: submitted (GT-occupied, non-test, non-seed) for original and confirmation splits, and the label-blind raw-data domain (all valid non-test non-seed pixels) as its own suite.
* **Selector equivalence**: calling `select_pseudolabels` with the run_selector_analysis.py configurations reproduced the cached EPG selection files exactly (ids and labels) in 60/60 cached folders (552 files, 0 mismatches).

Reading rules (from the plan): R1 = P minus post (and P minus independent) OA, paired over splits, two-sided 95% t-interval (df = n-1): above zero SUPPORTS, below zero AGAINST, else INCONCLUSIVE. R2 = SUPPORTED only if both P and CCMI beat every budget control with 95% intervals above zero. No multiplicity correction.

## Verdicts (every cell)

OA differences in percentage points (mean [95% CI], wins/n).

| exp | learner | suite | dataset | rho | R1: P - post | verdict | R1: P - independent | verdict | R2 | P - budget controls (prop; unif; uncont) | CCMI - budget controls |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E1 | RF | original | MUUFL | 0.05 | 2.12 [-0.40, 4.64] 5/5 | INCONCLUSIVE | 2.03 [-0.59, 4.65] 4/5 | INCONCLUSIVE | NOT SUPPORTED | proportional +1.73 [-0.15, 3.61]; uniform +4.83 [0.30, 9.36]; uncontested -1.91 [-5.83, 2.00] | proportional +1.73 [-0.06, 3.52]; uniform +4.83 [0.41, 9.26]; uncontested -1.91 [-5.84, 2.02] |
| E1 | RF | original | MUUFL | 0.10 | 3.70 [0.64, 6.76] 4/5 | SUPPORTS | 3.05 [0.22, 5.88] 5/5 | SUPPORTS | NOT SUPPORTED | proportional +3.20 [-0.24, 6.63]; uniform +4.09 [-0.11, 8.29]; uncontested -1.52 [-5.52, 2.47] | proportional +3.04 [-0.08, 6.15]; uniform +3.93 [-0.14, 8.00]; uncontested -1.68 [-5.62, 2.26] |
| E1 | RF | original | MUUFL | 0.15 | 2.44 [-0.37, 5.25] 4/5 | INCONCLUSIVE | 1.94 [-0.70, 4.57] 3/5 | INCONCLUSIVE | NOT SUPPORTED | proportional +3.21 [1.14, 5.28]; uniform +4.19 [2.21, 6.17]; uncontested -2.74 [-7.32, 1.84] | proportional +3.06 [0.97, 5.15]; uniform +4.04 [2.01, 6.06]; uncontested -2.89 [-7.61, 1.83] |
| E1 | RF | original | MUUFL | 0.20 | 2.88 [0.49, 5.26] 5/5 | SUPPORTS | 2.75 [0.57, 4.92] 5/5 | SUPPORTS | NOT SUPPORTED | proportional +3.31 [1.05, 5.57]; uniform +5.02 [4.09, 5.96]; uncontested -1.90 [-4.71, 0.91] | proportional +2.90 [1.04, 4.76]; uniform +4.61 [3.59, 5.64]; uncontested -2.31 [-5.63, 1.01] |
| E1 | RF | original | Trento | 0.05 | 1.49 [-1.27, 4.26] 3/5 | INCONCLUSIVE | 1.49 [-1.27, 4.26] 3/5 | INCONCLUSIVE | NOT SUPPORTED | proportional +1.36 [-1.07, 3.79]; uniform +1.50 [-1.33, 4.32]; uncontested -2.80 [-7.48, 1.87] | proportional +2.58 [-1.42, 6.58]; uniform +2.71 [-1.68, 7.11]; uncontested -1.59 [-4.28, 1.10] |
| E1 | RF | original | Trento | 0.10 | 1.64 [-1.19, 4.47] 3/5 | INCONCLUSIVE | 1.64 [-1.19, 4.47] 3/5 | INCONCLUSIVE | NOT SUPPORTED | proportional +1.70 [-1.19, 4.59]; uniform +2.14 [-1.51, 5.79]; uncontested -2.59 [-6.12, 0.95] | proportional +2.05 [-1.36, 5.46]; uniform +2.49 [-1.57, 6.54]; uncontested -2.24 [-5.08, 0.60] |
| E1 | RF | original | Houston | 0.05 | -0.02 [-1.24, 1.20] 3/5 | INCONCLUSIVE | -0.02 [-1.24, 1.20] 3/5 | INCONCLUSIVE | NOT SUPPORTED | proportional -0.08 [-1.15, 0.99]; uniform +0.04 [-0.24, 0.31]; uncontested -0.04 [-0.95, 0.87] | proportional -0.08 [-1.15, 0.99]; uniform +0.04 [-0.24, 0.31]; uncontested -0.04 [-0.95, 0.87] |
| E1 | RF | original | Houston | 0.10 | -0.34 [-1.93, 1.25] 3/5 | INCONCLUSIVE | -0.32 [-1.93, 1.28] 3/5 | INCONCLUSIVE | NOT SUPPORTED | proportional +0.28 [-1.41, 1.97]; uniform +0.07 [-1.34, 1.47]; uncontested -0.10 [-0.85, 0.65] | proportional +0.26 [-1.43, 1.96]; uniform +0.05 [-1.36, 1.46]; uncontested -0.11 [-0.86, 0.63] |
| E1 | RF | confirmation | MUUFL | 0.10 | -1.33 [-4.39, 1.73] 1/5 | INCONCLUSIVE | -1.07 [-4.13, 1.98] 2/5 | INCONCLUSIVE | NOT SUPPORTED | proportional -1.12 [-5.89, 3.65]; uniform +4.00 [-0.83, 8.84]; uncontested -2.19 [-6.50, 2.13] | proportional +0.22 [-1.08, 1.53]; uniform +2.91 [-4.15, 9.97]; uncontested -1.59 [-7.66, 4.48] |
| E1 | RF | raw_data | MUUFL | 0.10 | 2.43 [-1.91, 6.77] 4/5 | INCONCLUSIVE | 2.17 [-2.07, 6.42] 4/5 | INCONCLUSIVE | NOT SUPPORTED | proportional +1.99 [-1.47, 5.44]; uniform +3.41 [-0.31, 7.14]; uncontested -3.42 [-8.43, 1.59] | proportional +1.88 [-1.64, 5.39]; uniform +3.30 [-0.54, 7.15]; uncontested -3.53 [-8.70, 1.65] |
| E1 | RF | raw_data | Trento | 0.05 | -0.11 [-0.26, 0.03] 1/5 | INCONCLUSIVE | -0.11 [-0.26, 0.03] 1/5 | INCONCLUSIVE | NOT SUPPORTED (budget control better: budget_uncontested_independent) | proportional +0.11 [-0.17, 0.39]; uniform +0.29 [-0.71, 1.29]; uncontested -0.79 [-1.21, -0.37] | proportional +0.11 [-0.17, 0.39]; uniform +0.29 [-0.71, 1.29]; uncontested -0.79 [-1.21, -0.37] |
| E1 | RF | raw_data | Trento | 0.10 | 0.26 [0.07, 0.45] 5/5 | SUPPORTS | 0.26 [0.07, 0.45] 5/5 | SUPPORTS | NOT SUPPORTED | proportional +0.06 [-0.14, 0.25]; uniform +0.12 [-0.11, 0.34]; uncontested -0.07 [-0.39, 0.26] | proportional +0.06 [-0.14, 0.25]; uniform +0.12 [-0.11, 0.34]; uncontested -0.07 [-0.39, 0.26] |
| E1 | SVM | original | MUUFL | 0.05 | 0.52 [-2.40, 3.45] 4/5 | INCONCLUSIVE | 0.52 [-2.36, 3.39] 4/5 | INCONCLUSIVE | NOT SUPPORTED | proportional +0.10 [-2.54, 2.74]; uniform +1.07 [-1.60, 3.74]; uncontested -2.30 [-7.89, 3.30] | proportional -0.34 [-2.83, 2.14]; uniform +0.62 [-1.39, 2.63]; uncontested -2.74 [-9.49, 4.01] |
| E1 | SVM | original | MUUFL | 0.10 | 2.13 [-0.24, 4.49] 5/5 | INCONCLUSIVE | 2.07 [-0.42, 4.57] 5/5 | INCONCLUSIVE | NOT SUPPORTED | proportional +0.97 [-0.83, 2.76]; uniform +2.48 [-0.94, 5.90]; uncontested -1.52 [-5.98, 2.95] | proportional -0.77 [-4.80, 3.26]; uniform +0.74 [-2.57, 4.05]; uncontested -3.25 [-10.92, 4.41] |
| E1 | SVM | original | MUUFL | 0.15 | 1.49 [-1.49, 4.47] 3/5 | INCONCLUSIVE | 0.96 [-2.50, 4.42] 2/5 | INCONCLUSIVE | NOT SUPPORTED | proportional +1.85 [0.19, 3.50]; uniform +1.91 [-1.34, 5.16]; uncontested -2.77 [-7.39, 1.86] | proportional +1.54 [-0.33, 3.40]; uniform +1.60 [-2.03, 5.23]; uncontested -3.08 [-8.22, 2.06] |
| E1 | SVM | original | MUUFL | 0.20 | 2.44 [-0.80, 5.69] 4/5 | INCONCLUSIVE | 2.62 [-0.78, 6.03] 4/5 | INCONCLUSIVE | NOT SUPPORTED | proportional +2.27 [0.70, 3.85]; uniform +3.46 [1.21, 5.71]; uncontested -1.65 [-4.79, 1.49] | proportional +1.71 [-0.01, 3.43]; uniform +2.90 [0.14, 5.66]; uncontested -2.22 [-6.26, 1.82] |
| E1 | SVM | original | Trento | 0.05 | 1.49 [-1.11, 4.09] 2/5 | INCONCLUSIVE | 1.49 [-1.11, 4.09] 2/5 | INCONCLUSIVE | NOT SUPPORTED | proportional +1.55 [-1.13, 4.22]; uniform +1.53 [-1.10, 4.16]; uncontested -1.34 [-3.02, 0.34] | proportional +1.86 [-1.32, 5.04]; uniform +1.84 [-1.30, 4.98]; uncontested -1.03 [-2.34, 0.28] |
| E1 | SVM | original | Trento | 0.10 | 1.55 [-0.62, 3.71] 4/5 | INCONCLUSIVE | 1.55 [-0.62, 3.71] 4/5 | INCONCLUSIVE | NOT SUPPORTED | proportional +1.52 [-0.59, 3.62]; uniform +1.61 [-0.65, 3.87]; uncontested -0.68 [-1.94, 0.57] | proportional +1.74 [-0.78, 4.27]; uniform +1.84 [-0.78, 4.45]; uncontested -0.46 [-1.21, 0.30] |
| E1 | SVM | original | Houston | 0.05 | 0.05 [-0.48, 0.57] 2/5 | INCONCLUSIVE | 0.05 [-0.48, 0.57] 2/5 | INCONCLUSIVE | NOT SUPPORTED | proportional +0.13 [-0.15, 0.40]; uniform +0.22 [-0.50, 0.94]; uncontested -0.04 [-0.23, 0.15] | proportional +0.13 [-0.15, 0.40]; uniform +0.22 [-0.50, 0.94]; uncontested -0.04 [-0.23, 0.15] |
| E1 | SVM | original | Houston | 0.10 | -0.03 [-1.16, 1.10] 2/5 | INCONCLUSIVE | -0.01 [-1.15, 1.12] 2/5 | INCONCLUSIVE | NOT SUPPORTED | proportional +0.07 [-1.06, 1.21]; uniform +0.01 [-0.91, 0.94]; uncontested +0.14 [-0.29, 0.57] | proportional +0.03 [-1.12, 1.19]; uniform -0.03 [-0.91, 0.86]; uncontested +0.10 [-0.27, 0.47] |
| E1 | SVM | confirmation | MUUFL | 0.10 | 0.78 [0.40, 1.15] 5/5 | SUPPORTS | 1.03 [-0.04, 2.11] 5/5 | INCONCLUSIVE | NOT SUPPORTED | proportional -1.30 [-2.96, 0.36]; uniform +0.13 [-3.01, 3.27]; uncontested -0.63 [-3.74, 2.48] | proportional -0.88 [-1.89, 0.14]; uniform -0.23 [-4.97, 4.50]; uncontested -0.99 [-5.62, 3.65] |
| E1 | SVM | raw_data | MUUFL | 0.10 | 2.30 [-0.51, 5.11] 5/5 | INCONCLUSIVE | 1.97 [-1.26, 5.20] 4/5 | INCONCLUSIVE | NOT SUPPORTED | proportional +0.33 [-2.34, 3.00]; uniform +2.28 [-1.37, 5.92]; uncontested -1.76 [-6.13, 2.60] | proportional +0.45 [-2.24, 3.15]; uniform +2.40 [-1.40, 6.20]; uncontested -1.64 [-6.05, 2.76] |
| E1 | SVM | raw_data | Trento | 0.05 | 0.01 [-0.09, 0.11] 1/5 | INCONCLUSIVE | 0.01 [-0.09, 0.11] 1/5 | INCONCLUSIVE | NOT SUPPORTED | proportional -0.01 [-0.06, 0.04]; uniform +0.06 [-0.05, 0.16]; uncontested -1.11 [-3.13, 0.90] | proportional -0.01 [-0.06, 0.04]; uniform +0.06 [-0.05, 0.16]; uncontested -1.11 [-3.13, 0.90] |
| E1 | SVM | raw_data | Trento | 0.10 | 0.05 [-0.11, 0.21] 2/5 | INCONCLUSIVE | 0.05 [-0.11, 0.21] 2/5 | INCONCLUSIVE | NOT SUPPORTED | proportional +0.02 [-0.03, 0.06]; uniform +0.03 [-0.06, 0.13]; uncontested +0.06 [-0.16, 0.27] | proportional +0.02 [-0.03, 0.06]; uniform +0.03 [-0.06, 0.13]; uncontested +0.06 [-0.16, 0.27] |
| E2 | RF | original | MUUFL | 0.05 | 0.41 [-6.10, 6.92] 3/5 | INCONCLUSIVE | 0.41 [-6.08, 6.90] 3/5 | INCONCLUSIVE | NOT SUPPORTED | proportional +0.94 [-2.00, 3.88]; uniform -0.21 [-6.96, 6.53]; uncontested +2.93 [-1.02, 6.89] | proportional +0.98 [-1.93, 3.89]; uniform -0.17 [-6.94, 6.59]; uncontested +2.97 [-0.97, 6.92] |
| E2 | RF | original | MUUFL | 0.10 | 3.17 [-0.50, 6.85] 4/5 | INCONCLUSIVE | 3.21 [-0.53, 6.96] 4/5 | INCONCLUSIVE | NOT SUPPORTED | proportional +3.69 [-1.61, 8.98]; uniform +4.13 [-0.71, 8.96]; uncontested +4.90 [0.26, 9.53] | proportional +3.67 [-1.63, 8.97]; uniform +4.11 [-0.72, 8.95]; uncontested +4.88 [0.26, 9.50] |
| E2 | RF | original | Trento | 0.05 | 0.23 [-0.10, 0.56] 4/5 | INCONCLUSIVE | 0.23 [-0.10, 0.56] 4/5 | INCONCLUSIVE | NOT SUPPORTED | proportional +0.30 [-0.09, 0.70]; uniform +0.00 [-0.35, 0.36]; uncontested +0.11 [-0.28, 0.50] | proportional +0.30 [-0.09, 0.70]; uniform +0.00 [-0.35, 0.36]; uncontested +0.11 [-0.28, 0.50] |
| E2 | RF | original | Trento | 0.10 | 0.14 [-0.22, 0.49] 4/5 | INCONCLUSIVE | 0.14 [-0.22, 0.49] 4/5 | INCONCLUSIVE | NOT SUPPORTED | proportional +0.09 [-0.16, 0.34]; uniform -0.21 [-0.59, 0.17]; uncontested -0.02 [-0.24, 0.19] | proportional +0.09 [-0.16, 0.34]; uniform -0.21 [-0.59, 0.17]; uncontested -0.02 [-0.24, 0.19] |
| E2 | RF | original | Houston | 0.05 | 0.35 [-3.24, 3.95] 3/5 | INCONCLUSIVE | 0.35 [-3.24, 3.95] 3/5 | INCONCLUSIVE | NOT SUPPORTED | proportional -0.22 [-2.79, 2.36]; uniform -1.88 [-7.08, 3.33]; uncontested +1.01 [-2.18, 4.20] | proportional -0.22 [-2.79, 2.36]; uniform -1.88 [-7.08, 3.33]; uncontested +1.01 [-2.18, 4.20] |
| E2 | RF | original | Houston | 0.10 | -3.77 [-11.22, 3.68] 0/5 | INCONCLUSIVE | -3.77 [-11.23, 3.69] 0/5 | INCONCLUSIVE | NOT SUPPORTED | proportional -0.61 [-3.55, 2.34]; uniform -2.27 [-6.52, 1.98]; uncontested -1.73 [-6.62, 3.16] | proportional -0.61 [-3.55, 2.34]; uniform -2.27 [-6.52, 1.98]; uncontested -1.73 [-6.62, 3.16] |
| E2 | RF | confirmation | MUUFL | 0.05 | 0.70 [-1.92, 3.32] 3/5 | INCONCLUSIVE | 0.70 [-1.92, 3.32] 3/5 | INCONCLUSIVE | NOT SUPPORTED | proportional +1.60 [-2.10, 5.29]; uniform +3.67 [-2.11, 9.46]; uncontested +1.14 [-4.33, 6.61] | proportional +1.60 [-2.10, 5.29]; uniform +3.67 [-2.11, 9.46]; uncontested +1.14 [-4.33, 6.61] |
| E2 | RF | confirmation | MUUFL | 0.10 | 1.40 [-2.45, 5.25] 3/5 | INCONCLUSIVE | 1.42 [-2.40, 5.23] 3/5 | INCONCLUSIVE | NOT SUPPORTED | proportional -0.70 [-7.60, 6.20]; uniform +2.04 [-9.13, 13.20]; uncontested -1.37 [-8.92, 6.18] | proportional -0.70 [-7.60, 6.20]; uniform +2.04 [-9.13, 13.20]; uncontested -1.37 [-8.92, 6.18] |
| E2 | RF | raw_data | MUUFL | 0.05 | -0.44 [-7.44, 6.56] 2/5 | INCONCLUSIVE | -0.45 [-7.44, 6.55] 2/5 | INCONCLUSIVE | NOT SUPPORTED | proportional -0.43 [-3.92, 3.06]; uniform -1.19 [-8.29, 5.90]; uncontested +2.49 [-0.60, 5.59] | proportional -0.50 [-3.98, 2.99]; uniform -1.26 [-8.41, 5.89]; uncontested +2.43 [-0.64, 5.49] |
| E2 | RF | raw_data | MUUFL | 0.10 | 1.57 [-1.46, 4.61] 4/5 | INCONCLUSIVE | 1.58 [-1.44, 4.61] 4/5 | INCONCLUSIVE | NOT SUPPORTED | proportional +2.36 [-2.59, 7.30]; uniform +3.15 [-2.26, 8.56]; uncontested +2.55 [-3.04, 8.14] | proportional +2.38 [-2.54, 7.30]; uniform +3.18 [-2.20, 8.56]; uncontested +2.57 [-3.02, 8.17] |
| E2 | RF | raw_data | Trento | 0.05 | -0.13 [-0.49, 0.23] 2/5 | INCONCLUSIVE | -0.13 [-0.49, 0.23] 2/5 | INCONCLUSIVE | NOT SUPPORTED | proportional -0.16 [-0.59, 0.27]; uniform -0.08 [-0.27, 0.10]; uncontested +0.16 [-0.24, 0.56] | proportional -0.16 [-0.59, 0.27]; uniform -0.08 [-0.27, 0.10]; uncontested +0.16 [-0.24, 0.56] |
| E2 | RF | raw_data | Trento | 0.10 | -0.55 [-1.67, 0.57] 2/5 | INCONCLUSIVE | -0.55 [-1.67, 0.57] 2/5 | INCONCLUSIVE | NOT SUPPORTED | proportional +0.01 [-0.60, 0.62]; uniform -0.14 [-0.80, 0.53]; uncontested -0.09 [-0.36, 0.18] | proportional +0.01 [-0.60, 0.62]; uniform -0.14 [-0.80, 0.53]; uncontested -0.09 [-0.36, 0.18] |
| E2 | RF | raw_data | Houston | 0.05 | -0.45 [-4.60, 3.70] 3/5 | INCONCLUSIVE | -0.30 [-4.36, 3.75] 3/5 | INCONCLUSIVE | NOT SUPPORTED | proportional +1.21 [-1.64, 4.06]; uniform +1.45 [-1.98, 4.88]; uncontested +0.18 [-2.58, 2.94] | proportional +1.24 [-1.67, 4.15]; uniform +1.48 [-2.00, 4.97]; uncontested +0.21 [-2.56, 2.98] |
| E2 | RF | raw_data | Houston | 0.10 | -1.67 [-7.64, 4.30] 2/5 | INCONCLUSIVE | -1.13 [-6.90, 4.64] 2/5 | INCONCLUSIVE | NOT SUPPORTED | proportional +0.90 [-3.45, 5.26]; uniform +2.14 [-2.29, 6.58]; uncontested +1.79 [-1.50, 5.07] | proportional +0.81 [-3.62, 5.23]; uniform +2.05 [-2.60, 6.70]; uncontested +1.69 [-1.59, 4.97] |

Tally:

* E1 R1_vs_independent: INCONCLUSIVE 21, SUPPORTS 3
* E1 R1_vs_post: INCONCLUSIVE 20, SUPPORTS 4
* E1 R2: NOT SUPPORTED 24
* E2 R1_vs_independent: INCONCLUSIVE 14
* E2 R1_vs_post: INCONCLUSIVE 14
* E2 R2: NOT SUPPORTED 14

## Paired contrasts of P against every method (OA, pp)

Exact two-sided Wilcoxon signed-rank p (n = 5 gives a minimum of 0.0625). Per-split values in split order.

### E1 / RF / original / MUUFL / rho 0.05

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| budget_uncontested_independent | 58.26 | 51.10 | 5 | 1245 | 75.44 | 100.00 |
| class_count_matched_independent | 56.35 | 52.24 | 5 | 1245 | 75.17 | 100.00 |
| pre_admission_competitive | 56.35 | 52.30 | 5 | 1245 | 75.16 | 100.00 |
| fixed_ids_independent_labels | 56.35 | 52.30 | 5 | 1245 | 75.16 | 100.00 |
| count_matched_score | 55.16 | 52.71 | 5 | 1245 | 72.22 | 100.00 |
| random_removal_seed2 | 54.93 | 51.71 | 5 | 1245 | 72.92 | 100.00 |
| random_removal_seed4 | 54.74 | 51.58 | 5 | 1245 | 73.81 | 100.00 |
| budget_proportional_independent | 54.62 | 52.52 | 5 | 1245 | 75.44 | 100.00 |
| random_removal_seed3 | 54.55 | 51.47 | 5 | 1245 | 73.80 | 100.00 |
| quota_preserving_competitive | 54.38 | 51.49 | 5 | 1969 | 72.97 | 100.00 |
| post_admission_min_score_refill | 54.33 | 51.41 | 5 | 1969 | 72.98 | 100.00 |
| independent | 54.32 | 51.67 | 5 | 1935 | 73.38 | 100.00 |
| post_admission_min_score | 54.23 | 51.49 | 5 | 1935 | 73.43 | 100.00 |
| random_removal_seed1 | 54.18 | 51.89 | 5 | 1245 | 73.64 | 100.00 |
| seeds_only | 54.10 | 56.63 | 5 | 0 |  |  |
| random_removal_seed0 | 53.49 | 51.82 | 5 | 1245 | 73.06 | 100.00 |
| conflict_removal_only | 52.36 | 50.53 | 5 | 640 | 84.71 | 100.00 |
| budget_uniform_independent | 51.52 | 51.31 | 5 | 1245 | 75.26 | 100.00 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | +1.73 | [-0.15, 3.61] | 4/5 | 0.1250 | -0.23 | +2.06;-0.32;+3.83;+1.97;+1.10 |
| pre_admission_competitive - budget_uncontested_independent | -1.91 | [-5.83, 2.00] | 2/5 | 0.3125 | +1.20 | +1.10;-1.51;-5.55;+1.14;-4.75 |
| pre_admission_competitive - budget_uniform_independent | +4.83 | [0.30, 9.36] | 5/5 | 0.0625 | +0.98 | +8.62;+1.00;+8.38;+4.71;+1.43 |
| pre_admission_competitive - class_count_matched_independent | -0.00 | [-0.16, 0.15] | 1/5 | 1.0000 | +0.06 | +0.00;+0.00;+0.17;+0.00;-0.19 |
| pre_admission_competitive - conflict_removal_only | +3.99 | [-1.57, 9.55] | 4/5 | 0.1250 | +1.77 | +3.64;-3.48;+8.02;+5.22;+6.56 |
| pre_admission_competitive - count_matched_score | +1.18 | [-7.85, 10.22] | 3/5 | 0.8125 | -0.41 | +1.86;-0.90;-10.05;+6.83;+8.19 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | +2.03 | [-0.59, 4.65] | 4/5 | 0.1250 | +0.63 | +4.26;+0.36;+1.22;+4.31;-0.01 |
| pre_admission_competitive - post_admission_min_score | +2.12 | [-0.40, 4.64] | 5/5 | 0.0625 | +0.80 | +4.31;+0.36;+1.22;+4.31;+0.40 |
| pre_admission_competitive - post_admission_min_score_refill | +2.02 | [-0.52, 4.57] | 5/5 | 0.0625 | +0.89 | +4.18;+0.08;+0.74;+4.31;+0.80 |
| pre_admission_competitive - quota_preserving_competitive | +1.97 | [-0.63, 4.57] | 5/5 | 0.0625 | +0.81 | +4.18;+0.08;+0.74;+4.31;+0.53 |
| pre_admission_competitive - random_removal_seed0 | +2.85 | [0.06, 5.65] | 4/5 | 0.1250 | +0.48 | +5.01;+1.24;+4.77;+3.40;-0.15 |
| pre_admission_competitive - random_removal_seed1 | +2.17 | [-0.53, 4.86] | 5/5 | 0.0625 | +0.41 | +4.97;+0.13;+0.26;+3.87;+1.61 |
| pre_admission_competitive - random_removal_seed2 | +1.42 | [-1.65, 4.48] | 4/5 | 0.3125 | +0.59 | +3.81;+0.14;+0.20;+4.26;-1.33 |
| pre_admission_competitive - random_removal_seed3 | +1.79 | [-1.55, 5.14] | 4/5 | 0.1875 | +0.82 | +3.68;+0.63;+2.23;+4.63;-2.19 |
| pre_admission_competitive - random_removal_seed4 | +1.61 | [-1.10, 4.32] | 3/5 | 0.3125 | +0.72 | +4.31;-0.12;+0.59;+3.60;-0.34 |
| pre_admission_competitive - seeds_only | +2.25 | [-2.13, 6.63] | 4/5 | 0.3125 | -4.33 | +1.57;+3.98;+2.98;+6.06;-3.34 |
| class_count_matched_independent - budget_proportional_independent | +1.73 | [-0.06, 3.52] | 4/5 | 0.1250 | -0.28 | +2.06;-0.32;+3.66;+1.97;+1.29 |
| class_count_matched_independent - budget_uniform_independent | +4.83 | [0.41, 9.26] | 5/5 | 0.0625 | +0.93 | +8.62;+1.00;+8.21;+4.71;+1.62 |
| class_count_matched_independent - budget_uncontested_independent | -1.91 | [-5.84, 2.02] | 2/5 | 0.3125 | +1.14 | +1.10;-1.51;-5.72;+1.14;-4.56 |

### E1 / RF / original / MUUFL / rho 0.10

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| budget_uncontested_independent | 57.67 | 51.70 | 5 | 2484 | 72.48 | 100.00 |
| fixed_ids_independent_labels | 56.15 | 52.43 | 5 | 2484 | 72.96 | 100.00 |
| pre_admission_competitive | 56.15 | 52.43 | 5 | 2484 | 72.96 | 100.00 |
| class_count_matched_independent | 55.99 | 52.36 | 5 | 2484 | 72.92 | 100.00 |
| count_matched_score | 55.14 | 51.78 | 5 | 2484 | 64.54 | 100.00 |
| seeds_only | 54.10 | 56.63 | 5 | 0 |  |  |
| quota_preserving_competitive | 53.60 | 51.50 | 5 | 3933 | 64.74 | 100.00 |
| post_admission_min_score_refill | 53.45 | 51.33 | 5 | 3933 | 64.69 | 100.00 |
| independent | 53.10 | 52.07 | 5 | 3719 | 65.94 | 100.00 |
| budget_proportional_independent | 52.95 | 52.14 | 5 | 2484 | 72.46 | 100.00 |
| random_removal_seed0 | 52.73 | 51.58 | 5 | 2484 | 66.09 | 100.00 |
| random_removal_seed4 | 52.54 | 51.61 | 5 | 2484 | 66.41 | 100.00 |
| post_admission_min_score | 52.44 | 51.59 | 5 | 3719 | 66.31 | 100.00 |
| random_removal_seed2 | 52.44 | 51.22 | 5 | 2484 | 66.40 | 100.00 |
| random_removal_seed3 | 52.41 | 51.69 | 5 | 2484 | 66.69 | 100.00 |
| random_removal_seed1 | 52.33 | 51.36 | 5 | 2484 | 66.19 | 100.00 |
| budget_uniform_independent | 52.06 | 51.77 | 5 | 2484 | 71.28 | 100.00 |
| conflict_removal_only | 51.43 | 49.13 | 5 | 1283 | 80.86 | 100.00 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | +3.20 | [-0.24, 6.63] | 5/5 | 0.0625 | +0.28 | +5.08;+0.47;+6.66;+3.33;+0.43 |
| pre_admission_competitive - budget_uncontested_independent | -1.52 | [-5.52, 2.47] | 2/5 | 0.6250 | +0.72 | +1.40;-3.48;-1.11;+1.53;-5.94 |
| pre_admission_competitive - budget_uniform_independent | +4.09 | [-0.11, 8.29] | 4/5 | 0.1250 | +0.66 | +7.12;-0.55;+5.64;+6.63;+1.61 |
| pre_admission_competitive - class_count_matched_independent | +0.16 | [-0.28, 0.59] | 2/5 | 0.5000 | +0.07 | +0.07;+0.00;+0.78;+0.00;-0.06 |
| pre_admission_competitive - conflict_removal_only | +4.72 | [-4.84, 14.27] | 4/5 | 0.3125 | +3.30 | +0.84;-4.49;+16.12;+3.87;+7.24 |
| pre_admission_competitive - count_matched_score | +1.01 | [-2.36, 4.37] | 3/5 | 0.4375 | +0.64 | +2.12;-0.97;+1.00;-2.02;+4.90 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | +3.05 | [0.22, 5.88] | 5/5 | 0.0625 | +0.35 | +6.21;+0.02;+3.03;+3.91;+2.07 |
| pre_admission_competitive - post_admission_min_score | +3.70 | [0.64, 6.76] | 4/5 | 0.1250 | +0.83 | +6.51;-0.09;+3.15;+5.00;+3.94 |
| pre_admission_competitive - post_admission_min_score_refill | +2.70 | [-0.94, 6.34] | 4/5 | 0.1250 | +1.10 | +6.64;+1.04;+2.64;+4.20;-1.03 |
| pre_admission_competitive - quota_preserving_competitive | +2.54 | [-1.24, 6.33] | 4/5 | 0.1875 | +0.93 | +6.53;+1.04;+2.43;+4.20;-1.48 |
| pre_admission_competitive - random_removal_seed0 | +3.42 | [0.15, 6.69] | 4/5 | 0.1250 | +0.84 | +6.54;-0.08;+4.43;+4.61;+1.60 |
| pre_admission_competitive - random_removal_seed1 | +3.81 | [0.76, 6.86] | 4/5 | 0.1250 | +1.06 | +6.46;-0.24;+4.32;+4.01;+4.49 |
| pre_admission_competitive - random_removal_seed2 | +3.70 | [0.47, 6.94] | 4/5 | 0.1250 | +1.21 | +6.55;-0.55;+4.27;+3.81;+4.44 |
| pre_admission_competitive - random_removal_seed3 | +3.74 | [0.66, 6.81] | 5/5 | 0.0625 | +0.74 | +5.93;+0.36;+5.90;+4.51;+1.99 |
| pre_admission_competitive - random_removal_seed4 | +3.61 | [-0.34, 7.55] | 5/5 | 0.0625 | +0.82 | +6.33;+0.13;+6.90;+4.20;+0.49 |
| pre_admission_competitive - seeds_only | +2.05 | [-3.41, 7.51] | 4/5 | 0.3125 | -4.20 | +0.50;+3.60;+8.68;+0.54;-3.08 |
| class_count_matched_independent - budget_proportional_independent | +3.04 | [-0.08, 6.15] | 5/5 | 0.0625 | +0.21 | +5.01;+0.47;+5.88;+3.33;+0.49 |
| class_count_matched_independent - budget_uniform_independent | +3.93 | [-0.14, 8.00] | 4/5 | 0.1250 | +0.59 | +7.04;-0.55;+4.86;+6.63;+1.66 |
| class_count_matched_independent - budget_uncontested_independent | -1.68 | [-5.62, 2.26] | 2/5 | 0.3125 | +0.65 | +1.33;-3.48;-1.89;+1.53;-5.89 |

### E1 / RF / original / MUUFL / rho 0.15

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| budget_uncontested_independent | 58.54 | 52.93 | 5 | 3724 | 70.83 | 100.00 |
| fixed_ids_independent_labels | 55.80 | 52.94 | 5 | 3724 | 70.52 | 100.00 |
| pre_admission_competitive | 55.80 | 52.94 | 5 | 3724 | 70.52 | 100.00 |
| class_count_matched_independent | 55.65 | 53.12 | 5 | 3724 | 70.37 | 100.00 |
| count_matched_score | 55.41 | 51.61 | 5 | 3724 | 61.59 | 100.00 |
| quota_preserving_competitive | 54.49 | 51.78 | 5 | 5898 | 60.73 | 100.00 |
| post_admission_min_score_refill | 54.38 | 51.60 | 5 | 5898 | 60.64 | 100.00 |
| seeds_only | 54.10 | 56.63 | 5 | 0 |  |  |
| independent | 53.86 | 52.52 | 5 | 5345 | 61.60 | 100.00 |
| random_removal_seed3 | 53.76 | 52.47 | 5 | 3724 | 62.69 | 100.00 |
| random_removal_seed1 | 53.66 | 52.31 | 5 | 3724 | 62.53 | 100.00 |
| conflict_removal_only | 53.61 | 50.38 | 5 | 1942 | 77.89 | 100.00 |
| random_removal_seed4 | 53.53 | 52.09 | 5 | 3724 | 62.62 | 100.00 |
| random_removal_seed2 | 53.51 | 52.39 | 5 | 3724 | 62.68 | 100.00 |
| post_admission_min_score | 53.36 | 52.21 | 5 | 5345 | 62.70 | 100.00 |
| random_removal_seed0 | 53.11 | 52.81 | 5 | 3724 | 62.84 | 100.00 |
| budget_proportional_independent | 52.59 | 52.11 | 5 | 3724 | 67.41 | 100.00 |
| budget_uniform_independent | 51.61 | 51.48 | 5 | 3724 | 65.94 | 100.00 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | +3.21 | [1.14, 5.28] | 5/5 | 0.0625 | +0.83 | +4.83;+0.60;+3.28;+4.45;+2.89 |
| pre_admission_competitive - budget_uncontested_independent | -2.74 | [-7.32, 1.84] | 1/5 | 0.1875 | +0.01 | -0.17;-5.00;-2.67;+1.69;-7.54 |
| pre_admission_competitive - budget_uniform_independent | +4.19 | [2.21, 6.17] | 5/5 | 0.0625 | +1.46 | +4.93;+2.46;+5.61;+5.47;+2.47 |
| pre_admission_competitive - class_count_matched_independent | +0.15 | [-0.08, 0.38] | 3/5 | 0.2500 | -0.18 | +0.05;+0.00;+0.33;+0.00;+0.38 |
| pre_admission_competitive - conflict_removal_only | +2.19 | [-5.30, 9.69] | 3/5 | 0.4375 | +2.56 | -1.12;-5.46;+9.67;+1.26;+6.61 |
| pre_admission_competitive - count_matched_score | +0.40 | [-2.04, 2.83] | 3/5 | 0.8125 | +1.33 | +0.14;+0.47;-0.17;-1.94;+3.48 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | +1.94 | [-0.70, 4.57] | 3/5 | 0.3125 | +0.42 | +4.25;-0.36;+2.02;+3.81;-0.03 |
| pre_admission_competitive - post_admission_min_score | +2.44 | [-0.37, 5.25] | 4/5 | 0.1250 | +0.73 | +4.39;-0.52;+2.02;+4.98;+1.32 |
| pre_admission_competitive - post_admission_min_score_refill | +1.42 | [-3.66, 6.50] | 4/5 | 0.3125 | +1.34 | +4.77;+1.46;+0.18;+5.45;-4.74 |
| pre_admission_competitive - quota_preserving_competitive | +1.31 | [-3.96, 6.59] | 3/5 | 0.6250 | +1.16 | +4.79;+1.46;-0.21;+5.54;-5.01 |
| pre_admission_competitive - random_removal_seed0 | +2.69 | [-0.08, 5.45] | 4/5 | 0.1250 | +0.13 | +4.50;-0.46;+2.16;+5.15;+2.08 |
| pre_admission_competitive - random_removal_seed1 | +2.14 | [-0.60, 4.88] | 4/5 | 0.1875 | +0.63 | +4.08;-0.55;+2.31;+4.46;+0.38 |
| pre_admission_competitive - random_removal_seed2 | +2.29 | [-0.53, 5.11] | 4/5 | 0.1250 | +0.55 | +4.20;-0.63;+1.49;+4.96;+1.45 |
| pre_admission_competitive - random_removal_seed3 | +2.04 | [-0.56, 4.63] | 4/5 | 0.1250 | +0.47 | +4.06;-0.59;+1.52;+4.27;+0.93 |
| pre_admission_competitive - random_removal_seed4 | +2.27 | [-0.50, 5.04] | 4/5 | 0.1250 | +0.85 | +4.19;-0.61;+1.35;+4.83;+1.58 |
| pre_admission_competitive - seeds_only | +1.70 | [-4.46, 7.86] | 2/5 | 0.8125 | -3.69 | -1.03;+5.32;+8.31;-0.27;-3.81 |
| class_count_matched_independent - budget_proportional_independent | +3.06 | [0.97, 5.15] | 5/5 | 0.0625 | +1.02 | +4.78;+0.60;+2.96;+4.45;+2.51 |
| class_count_matched_independent - budget_uniform_independent | +4.04 | [2.01, 6.06] | 5/5 | 0.0625 | +1.65 | +4.88;+2.46;+5.28;+5.47;+2.09 |
| class_count_matched_independent - budget_uncontested_independent | -2.89 | [-7.61, 1.83] | 1/5 | 0.1875 | +0.19 | -0.22;-5.00;-3.00;+1.69;-7.92 |

### E1 / RF / original / MUUFL / rho 0.20

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| budget_uncontested_independent | 58.64 | 53.84 | 5 | 4963 | 69.62 | 100.00 |
| pre_admission_competitive | 56.74 | 53.66 | 5 | 4963 | 68.59 | 100.00 |
| count_matched_score | 56.71 | 51.98 | 5 | 4963 | 60.80 | 100.00 |
| class_count_matched_independent | 56.33 | 53.71 | 5 | 4963 | 68.43 | 100.00 |
| conflict_removal_only | 55.50 | 50.11 | 5 | 2616 | 75.98 | 100.00 |
| fixed_ids_independent_labels | 55.43 | 54.65 | 4 | 4969 | 70.73 | 100.00 |
| seeds_only | 54.10 | 56.63 | 5 | 0 |  |  |
| random_removal_seed2 | 54.01 | 52.67 | 5 | 4963 | 61.16 | 100.00 |
| independent | 54.00 | 52.61 | 5 | 6822 | 59.72 | 100.00 |
| post_admission_min_score_refill | 53.91 | 50.82 | 5 | 7861 | 58.45 | 100.00 |
| random_removal_seed4 | 53.91 | 53.10 | 5 | 4963 | 61.07 | 100.00 |
| quota_preserving_competitive | 53.89 | 50.88 | 5 | 7861 | 58.61 | 100.00 |
| post_admission_min_score | 53.87 | 52.68 | 5 | 6822 | 61.20 | 100.00 |
| random_removal_seed3 | 53.83 | 52.77 | 5 | 4963 | 60.86 | 100.00 |
| random_removal_seed1 | 53.47 | 52.36 | 5 | 4963 | 61.17 | 100.00 |
| random_removal_seed0 | 53.45 | 52.83 | 5 | 4963 | 61.25 | 100.00 |
| budget_proportional_independent | 53.43 | 52.42 | 5 | 4963 | 64.66 | 100.00 |
| budget_uniform_independent | 51.72 | 51.75 | 5 | 4963 | 63.27 | 100.00 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | +3.31 | [1.05, 5.57] | 5/5 | 0.0625 | +1.24 | +3.87;+0.32;+4.23;+3.07;+5.07 |
| pre_admission_competitive - budget_uncontested_independent | -1.90 | [-4.71, 0.91] | 1/5 | 0.1875 | -0.18 | -0.94;-4.07;-3.32;+1.57;-2.74 |
| pre_admission_competitive - budget_uniform_independent | +5.02 | [4.09, 5.96] | 5/5 | 0.0625 | +1.92 | +4.44;+4.01;+5.63;+5.34;+5.68 |
| pre_admission_competitive - class_count_matched_independent | +0.41 | [-0.73, 1.56] | 2/5 | 0.8125 | -0.05 | -0.03;-0.03;+0.18;-0.11;+2.05 |
| pre_admission_competitive - conflict_removal_only | +1.25 | [-4.70, 7.19] | 3/5 | 0.6250 | +3.55 | -2.81;-3.87;+4.92;+0.78;+7.20 |
| pre_admission_competitive - count_matched_score | +0.03 | [-4.74, 4.80] | 2/5 | 1.0000 | +1.68 | -0.00;+0.45;-3.30;-3.17;+6.16 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/4 |  | +0.00 | +0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | +2.75 | [0.57, 4.92] | 5/5 | 0.0625 | +1.05 | +3.64;+0.37;+1.43;+3.88;+4.42 |
| pre_admission_competitive - post_admission_min_score | +2.88 | [0.49, 5.26] | 5/5 | 0.0625 | +0.98 | +3.65;+0.19;+1.57;+4.32;+4.65 |
| pre_admission_competitive - post_admission_min_score_refill | +2.84 | [-0.29, 5.96] | 4/5 | 0.1250 | +2.85 | +4.25;+1.93;+3.29;+5.65;-0.95 |
| pre_admission_competitive - quota_preserving_competitive | +2.85 | [-0.30, 6.01] | 4/5 | 0.1250 | +2.78 | +4.26;+1.98;+3.21;+5.76;-0.95 |
| pre_admission_competitive - random_removal_seed0 | +3.30 | [0.72, 5.87] | 5/5 | 0.0625 | +0.84 | +3.38;+1.21;+1.49;+4.10;+6.29 |
| pre_admission_competitive - random_removal_seed1 | +3.27 | [0.71, 5.82] | 5/5 | 0.0625 | +1.30 | +3.69;+0.01;+2.74;+4.62;+5.28 |
| pre_admission_competitive - random_removal_seed2 | +2.73 | [0.60, 4.86] | 5/5 | 0.0625 | +0.99 | +3.55;+0.60;+1.20;+4.41;+3.89 |
| pre_admission_competitive - random_removal_seed3 | +2.92 | [0.17, 5.66] | 4/5 | 0.1250 | +0.89 | +3.65;-0.05;+1.32;+4.40;+5.26 |
| pre_admission_competitive - random_removal_seed4 | +2.84 | [0.49, 5.18] | 5/5 | 0.0625 | +0.56 | +3.39;+0.18;+1.65;+4.27;+4.68 |
| pre_admission_competitive - seeds_only | +2.65 | [-3.68, 8.97] | 3/5 | 0.6250 | -2.97 | -1.44;+6.97;+9.16;-2.00;+0.53 |
| class_count_matched_independent - budget_proportional_independent | +2.90 | [1.04, 4.76] | 5/5 | 0.0625 | +1.29 | +3.91;+0.35;+4.05;+3.19;+3.02 |
| class_count_matched_independent - budget_uniform_independent | +4.61 | [3.59, 5.64] | 5/5 | 0.0625 | +1.97 | +4.48;+4.04;+5.45;+5.46;+3.63 |
| class_count_matched_independent - budget_uncontested_independent | -2.31 | [-5.63, 1.01] | 1/5 | 0.1875 | -0.13 | -0.91;-4.05;-3.51;+1.69;-4.79 |

### E1 / RF / original / Trento / rho 0.05

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| seeds_only | 90.24 | 88.60 | 5 | 0 |  |  |
| budget_uncontested_independent | 88.67 | 87.86 | 5 | 468 | 98.98 | 100.00 |
| count_matched_score | 88.52 | 87.76 | 5 | 468 | 99.10 | 100.00 |
| conflict_removal_only | 87.38 | 87.54 | 5 | 435 | 99.13 | 100.00 |
| class_count_matched_independent | 87.08 | 87.42 | 5 | 468 | 98.65 | 100.00 |
| pre_admission_competitive | 85.86 | 86.89 | 5 | 468 | 98.69 | 100.00 |
| fixed_ids_independent_labels | 85.86 | 86.89 | 5 | 468 | 98.69 | 100.00 |
| random_removal_seed1 | 84.88 | 86.48 | 5 | 468 | 96.03 | 100.00 |
| random_removal_seed0 | 84.72 | 86.51 | 5 | 468 | 96.00 | 100.00 |
| random_removal_seed2 | 84.59 | 86.33 | 5 | 468 | 96.00 | 100.00 |
| budget_proportional_independent | 84.50 | 86.24 | 5 | 468 | 96.09 | 100.00 |
| random_removal_seed4 | 84.49 | 86.45 | 5 | 468 | 95.92 | 100.00 |
| quota_preserving_competitive | 84.37 | 86.22 | 5 | 487 | 95.96 | 100.00 |
| post_admission_min_score_refill | 84.37 | 86.22 | 5 | 487 | 95.96 | 100.00 |
| independent | 84.37 | 86.21 | 5 | 487 | 95.99 | 100.00 |
| post_admission_min_score | 84.37 | 86.21 | 5 | 487 | 95.99 | 100.00 |
| budget_uniform_independent | 84.37 | 86.27 | 5 | 468 | 95.67 | 100.00 |
| random_removal_seed3 | 84.29 | 86.25 | 5 | 468 | 95.92 | 100.00 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | +1.36 | [-1.07, 3.79] | 4/5 | 0.1250 | +0.65 | +1.35;+4.73;+0.00;+0.08;+0.63 |
| pre_admission_competitive - budget_uncontested_independent | -2.80 | [-7.48, 1.87] | 0/5 | 0.1250 | -0.97 | -7.37;-6.45;+0.00;-0.08;-0.12 |
| pre_admission_competitive - budget_uniform_independent | +1.50 | [-1.33, 4.32] | 3/5 | 0.2500 | +0.62 | +1.66;+5.37;+0.00;-0.11;+0.56 |
| pre_admission_competitive - class_count_matched_independent | -1.22 | [-3.60, 1.16] | 0/5 | 0.5000 | -0.54 | -4.37;-1.72;+0.00;+0.00;+0.00 |
| pre_admission_competitive - conflict_removal_only | -1.51 | [-4.86, 1.83] | 1/5 | 0.3750 | -0.65 | -1.84;-6.08;+0.00;-0.06;+0.40 |
| pre_admission_competitive - count_matched_score | -2.66 | [-7.33, 2.01] | 1/5 | 0.3750 | -0.87 | -6.89;-6.64;+0.00;-0.26;+0.50 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | +1.49 | [-1.27, 4.26] | 3/5 | 0.2500 | +0.68 | +2.10;+5.15;+0.00;-0.05;+0.27 |
| pre_admission_competitive - post_admission_min_score | +1.49 | [-1.27, 4.26] | 3/5 | 0.2500 | +0.68 | +2.10;+5.15;+0.00;-0.05;+0.27 |
| pre_admission_competitive - post_admission_min_score_refill | +1.49 | [-1.27, 4.25] | 3/5 | 0.2500 | +0.67 | +2.07;+5.15;+0.00;-0.05;+0.27 |
| pre_admission_competitive - quota_preserving_competitive | +1.49 | [-1.27, 4.25] | 3/5 | 0.2500 | +0.67 | +2.07;+5.15;+0.00;-0.05;+0.27 |
| pre_admission_competitive - random_removal_seed0 | +1.14 | [-1.58, 3.86] | 3/5 | 0.3750 | +0.38 | +0.38;+4.98;+0.00;-0.41;+0.73 |
| pre_admission_competitive - random_removal_seed1 | +0.98 | [-2.24, 4.20] | 2/5 | 0.8750 | +0.41 | -0.79;+5.54;+0.00;-0.36;+0.52 |
| pre_admission_competitive - random_removal_seed2 | +1.28 | [-1.03, 3.58] | 4/5 | 0.1250 | +0.56 | +1.55;+4.41;+0.00;+0.22;+0.20 |
| pre_admission_competitive - random_removal_seed3 | +1.57 | [-1.21, 4.35] | 3/5 | 0.2500 | +0.63 | +2.02;+5.29;+0.00;-0.03;+0.58 |
| pre_admission_competitive - random_removal_seed4 | +1.37 | [-0.93, 3.67] | 4/5 | 0.1250 | +0.44 | +1.81;+4.42;+0.00;+0.08;+0.53 |
| pre_admission_competitive - seeds_only | -4.38 | [-11.09, 2.33] | 1/5 | 0.1875 | -1.71 | -5.86;-10.88;-6.52;-2.21;+3.56 |
| class_count_matched_independent - budget_proportional_independent | +2.58 | [-1.42, 6.58] | 4/5 | 0.1250 | +1.19 | +5.72;+6.45;+0.00;+0.08;+0.63 |
| class_count_matched_independent - budget_uniform_independent | +2.71 | [-1.68, 7.11] | 3/5 | 0.2500 | +1.16 | +6.03;+7.09;+0.00;-0.11;+0.56 |
| class_count_matched_independent - budget_uncontested_independent | -1.59 | [-4.28, 1.10] | 0/5 | 0.1250 | -0.43 | -3.00;-4.73;+0.00;-0.08;-0.12 |

### E1 / RF / original / Trento / rho 0.10

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| seeds_only | 90.24 | 88.60 | 5 | 0 |  |  |
| count_matched_score | 87.91 | 88.71 | 5 | 933 | 98.91 | 100.00 |
| budget_uncontested_independent | 87.49 | 89.02 | 5 | 933 | 98.90 | 100.00 |
| conflict_removal_only | 85.88 | 88.56 | 5 | 875 | 99.13 | 100.00 |
| class_count_matched_independent | 85.26 | 88.11 | 5 | 933 | 98.60 | 100.00 |
| pre_admission_competitive | 84.91 | 87.96 | 5 | 933 | 98.62 | 100.00 |
| fixed_ids_independent_labels | 84.91 | 87.96 | 5 | 933 | 98.62 | 100.00 |
| random_removal_seed0 | 83.41 | 87.43 | 5 | 933 | 95.97 | 100.00 |
| quota_preserving_competitive | 83.36 | 87.35 | 5 | 971 | 95.97 | 100.00 |
| post_admission_min_score_refill | 83.36 | 87.35 | 5 | 971 | 95.97 | 100.00 |
| random_removal_seed2 | 83.35 | 87.41 | 5 | 933 | 96.17 | 100.00 |
| independent | 83.27 | 87.26 | 5 | 969 | 96.12 | 100.00 |
| post_admission_min_score | 83.27 | 87.26 | 5 | 969 | 96.12 | 100.00 |
| budget_proportional_independent | 83.21 | 87.31 | 5 | 933 | 96.11 | 100.00 |
| random_removal_seed4 | 83.20 | 87.31 | 5 | 933 | 96.03 | 100.00 |
| random_removal_seed3 | 83.18 | 87.25 | 5 | 933 | 96.01 | 100.00 |
| random_removal_seed1 | 83.16 | 87.30 | 5 | 933 | 96.15 | 100.00 |
| budget_uniform_independent | 82.77 | 87.10 | 5 | 933 | 95.85 | 100.00 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | +1.70 | [-1.19, 4.59] | 3/5 | 0.2500 | +0.64 | +4.70;+3.73;+0.00;+0.11;-0.06 |
| pre_admission_competitive - budget_uncontested_independent | -2.59 | [-6.12, 0.95] | 0/5 | 0.1250 | -1.06 | -3.09;-6.95;+0.00;-0.07;-2.82 |
| pre_admission_competitive - budget_uniform_independent | +2.14 | [-1.51, 5.79] | 4/5 | 0.1250 | +0.86 | +6.42;+4.02;+0.00;+0.06;+0.19 |
| pre_admission_competitive - class_count_matched_independent | -0.35 | [-1.20, 0.50] | 0/5 | 0.2500 | -0.16 | -0.08;-1.57;+0.00;-0.09;+0.00 |
| pre_admission_competitive - conflict_removal_only | -0.97 | [-3.88, 1.93] | 1/5 | 0.6250 | -0.61 | +1.97;-4.46;+0.00;-1.00;-1.38 |
| pre_admission_competitive - count_matched_score | -3.00 | [-7.08, 1.08] | 0/5 | 0.1250 | -0.75 | -2.44;-3.65;+0.00;-8.28;-0.63 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | +1.64 | [-1.19, 4.47] | 3/5 | 0.3750 | +0.69 | +4.63;+3.58;+0.00;-0.09;+0.07 |
| pre_admission_competitive - post_admission_min_score | +1.64 | [-1.19, 4.47] | 3/5 | 0.3750 | +0.69 | +4.63;+3.58;+0.00;-0.09;+0.07 |
| pre_admission_competitive - post_admission_min_score_refill | +1.55 | [-1.11, 4.20] | 3/5 | 0.3750 | +0.61 | +4.25;+3.50;+0.00;-0.09;+0.07 |
| pre_admission_competitive - quota_preserving_competitive | +1.55 | [-1.11, 4.20] | 3/5 | 0.3750 | +0.61 | +4.25;+3.50;+0.00;-0.09;+0.07 |
| pre_admission_competitive - random_removal_seed0 | +1.50 | [-1.22, 4.22] | 3/5 | 0.3750 | +0.53 | +4.46;+3.24;+0.00;-0.20;+0.01 |
| pre_admission_competitive - random_removal_seed1 | +1.75 | [-1.16, 4.66] | 3/5 | 0.2500 | +0.65 | +4.90;+3.61;+0.00;-0.20;+0.44 |
| pre_admission_competitive - random_removal_seed2 | +1.55 | [-1.06, 4.17] | 3/5 | 0.2500 | +0.55 | +4.10;+3.61;+0.00;-0.06;+0.12 |
| pre_admission_competitive - random_removal_seed3 | +1.72 | [-1.27, 4.72] | 2/5 | 0.6250 | +0.71 | +4.86;+3.81;+0.00;-0.04;-0.01 |
| pre_admission_competitive - random_removal_seed4 | +1.71 | [-1.13, 4.55] | 3/5 | 0.2500 | +0.65 | +4.59;+3.78;+0.00;-0.17;+0.34 |
| pre_admission_competitive - seeds_only | -5.34 | [-11.04, 0.37] | 0/5 | 0.0625 | -0.64 | -2.05;-12.55;-4.41;-6.68;-0.99 |
| class_count_matched_independent - budget_proportional_independent | +2.05 | [-1.36, 5.46] | 3/5 | 0.2500 | +0.80 | +4.79;+5.31;+0.00;+0.20;-0.06 |
| class_count_matched_independent - budget_uniform_independent | +2.49 | [-1.57, 6.54] | 4/5 | 0.1250 | +1.02 | +6.50;+5.59;+0.00;+0.15;+0.19 |
| class_count_matched_independent - budget_uncontested_independent | -2.24 | [-5.08, 0.60] | 1/5 | 0.2500 | -0.90 | -3.01;-5.38;+0.00;+0.03;-2.82 |

### E1 / RF / original / Houston / rho 0.05

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| seeds_only | 58.70 | 61.86 | 5 | 0 |  |  |
| random_removal_seed1 | 57.76 | 59.60 | 5 | 192 | 91.00 | 100.00 |
| random_removal_seed4 | 57.62 | 59.52 | 5 | 192 | 90.89 | 100.00 |
| random_removal_seed0 | 57.56 | 59.40 | 5 | 192 | 91.09 | 100.00 |
| random_removal_seed2 | 57.27 | 59.33 | 5 | 192 | 91.19 | 100.00 |
| count_matched_score | 57.25 | 59.46 | 5 | 192 | 91.27 | 100.00 |
| budget_proportional_independent | 57.23 | 59.11 | 5 | 192 | 91.19 | 100.00 |
| quota_preserving_competitive | 57.20 | 59.32 | 5 | 224 | 90.49 | 100.00 |
| post_admission_min_score_refill | 57.20 | 59.32 | 5 | 224 | 90.49 | 100.00 |
| budget_uncontested_independent | 57.19 | 58.80 | 5 | 192 | 90.81 | 100.00 |
| post_admission_min_score | 57.17 | 59.19 | 5 | 222 | 90.57 | 100.00 |
| independent | 57.17 | 59.19 | 5 | 222 | 90.57 | 100.00 |
| fixed_ids_independent_labels | 57.15 | 58.52 | 5 | 192 | 91.65 | 100.00 |
| class_count_matched_independent | 57.15 | 58.52 | 5 | 192 | 91.65 | 100.00 |
| pre_admission_competitive | 57.15 | 58.52 | 5 | 192 | 91.65 | 100.00 |
| budget_uniform_independent | 57.11 | 58.78 | 5 | 192 | 91.99 | 100.00 |
| random_removal_seed3 | 56.90 | 58.85 | 5 | 192 | 91.18 | 100.00 |
| conflict_removal_only | 56.26 | 57.85 | 5 | 176 | 90.03 | 100.00 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | -0.08 | [-1.15, 0.99] | 3/5 | 1.0000 | -0.59 | +0.03;-0.85;-1.06;+0.89;+0.60 |
| pre_admission_competitive - budget_uncontested_independent | -0.04 | [-0.95, 0.87] | 3/5 | 0.8750 | -0.28 | +0.09;+0.68;-1.26;+0.00;+0.31 |
| pre_admission_competitive - budget_uniform_independent | +0.04 | [-0.24, 0.31] | 3/5 | 0.8125 | -0.26 | +0.24;-0.02;-0.31;+0.09;+0.20 |
| pre_admission_competitive - class_count_matched_independent | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - conflict_removal_only | +0.89 | [-0.66, 2.44] | 4/5 | 0.1250 | +0.67 | -0.04;+0.26;+0.55;+0.62;+3.07 |
| pre_admission_competitive - count_matched_score | -0.11 | [-2.16, 1.94] | 2/5 | 1.0000 | -0.94 | -0.12;-0.55;-2.55;+0.85;+1.84 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | -0.02 | [-1.24, 1.20] | 3/5 | 0.8125 | -0.68 | -0.03;+0.26;-1.70;+0.62;+0.73 |
| pre_admission_competitive - post_admission_min_score | -0.02 | [-1.24, 1.20] | 3/5 | 0.8125 | -0.68 | -0.03;+0.26;-1.70;+0.62;+0.73 |
| pre_admission_competitive - post_admission_min_score_refill | -0.05 | [-1.34, 1.24] | 3/5 | 0.8125 | -0.80 | -0.03;+0.26;-1.83;+0.62;+0.73 |
| pre_admission_competitive - quota_preserving_competitive | -0.05 | [-1.34, 1.24] | 3/5 | 0.8125 | -0.80 | -0.03;+0.26;-1.83;+0.62;+0.73 |
| pre_admission_competitive - random_removal_seed0 | -0.41 | [-2.23, 1.40] | 2/5 | 0.6250 | -0.89 | -0.63;-1.09;-2.40;+0.99;+1.05 |
| pre_admission_competitive - random_removal_seed1 | -0.62 | [-2.54, 1.31] | 3/5 | 0.8125 | -1.09 | +0.37;-1.94;-2.63;+0.40;+0.72 |
| pre_admission_competitive - random_removal_seed2 | -0.12 | [-1.22, 0.98] | 2/5 | 0.8125 | -0.82 | -0.03;-0.84;-1.19;+0.85;+0.61 |
| pre_admission_competitive - random_removal_seed3 | +0.25 | [-1.03, 1.53] | 3/5 | 0.8125 | -0.34 | +1.20;-1.34;-0.16;+0.99;+0.58 |
| pre_admission_competitive - random_removal_seed4 | -0.48 | [-2.46, 1.51] | 2/5 | 0.8125 | -1.01 | -0.89;-0.59;-2.86;+0.72;+1.23 |
| pre_admission_competitive - seeds_only | -1.55 | [-3.64, 0.53] | 2/5 | 0.3125 | -3.34 | -1.52;-3.04;-3.43;+0.03;+0.19 |
| class_count_matched_independent - budget_proportional_independent | -0.08 | [-1.15, 0.99] | 3/5 | 1.0000 | -0.59 | +0.03;-0.85;-1.06;+0.89;+0.60 |
| class_count_matched_independent - budget_uniform_independent | +0.04 | [-0.24, 0.31] | 3/5 | 0.8125 | -0.26 | +0.24;-0.02;-0.31;+0.09;+0.20 |
| class_count_matched_independent - budget_uncontested_independent | -0.04 | [-0.95, 0.87] | 3/5 | 0.8750 | -0.28 | +0.09;+0.68;-1.26;+0.00;+0.31 |

### E1 / RF / original / Houston / rho 0.10

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| post_admission_min_score | 59.79 | 61.45 | 5 | 432 | 88.69 | 100.00 |
| independent | 59.77 | 61.42 | 5 | 432 | 88.56 | 100.00 |
| budget_uncontested_independent | 59.55 | 61.25 | 5 | 375 | 89.54 | 100.00 |
| fixed_ids_independent_labels | 59.45 | 61.36 | 5 | 375 | 90.30 | 100.00 |
| pre_admission_competitive | 59.45 | 61.36 | 5 | 375 | 90.30 | 100.00 |
| class_count_matched_independent | 59.43 | 61.30 | 5 | 375 | 90.25 | 100.00 |
| budget_uniform_independent | 59.38 | 60.85 | 5 | 375 | 89.93 | 100.00 |
| random_removal_seed1 | 59.25 | 61.09 | 5 | 375 | 88.67 | 100.00 |
| count_matched_score | 59.17 | 61.22 | 5 | 375 | 90.38 | 100.00 |
| budget_proportional_independent | 59.17 | 60.86 | 5 | 375 | 89.13 | 100.00 |
| random_removal_seed3 | 58.97 | 60.87 | 5 | 375 | 88.95 | 100.00 |
| conflict_removal_only | 58.86 | 60.18 | 5 | 345 | 89.45 | 100.00 |
| post_admission_min_score_refill | 58.83 | 60.78 | 5 | 439 | 88.32 | 100.00 |
| quota_preserving_competitive | 58.83 | 60.78 | 5 | 439 | 88.32 | 100.00 |
| random_removal_seed2 | 58.81 | 60.74 | 5 | 375 | 88.44 | 100.00 |
| seeds_only | 58.70 | 61.86 | 5 | 0 |  |  |
| random_removal_seed4 | 58.59 | 60.43 | 5 | 375 | 88.34 | 100.00 |
| random_removal_seed0 | 58.34 | 60.10 | 5 | 375 | 88.55 | 100.00 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | +0.28 | [-1.41, 1.97] | 3/5 | 0.6250 | +0.50 | +0.54;-1.75;+2.01;+0.63;-0.04 |
| pre_admission_competitive - budget_uncontested_independent | -0.10 | [-0.85, 0.65] | 3/5 | 1.0000 | +0.11 | -0.04;-1.09;+0.57;+0.01;+0.07 |
| pre_admission_competitive - budget_uniform_independent | +0.07 | [-1.34, 1.47] | 2/5 | 1.0000 | +0.50 | +1.80;-1.23;-0.50;+0.39;-0.12 |
| pre_admission_competitive - class_count_matched_independent | +0.02 | [-0.03, 0.06] | 1/5 | 1.0000 | +0.05 | +0.00;+0.00;+0.00;+0.00;+0.08 |
| pre_admission_competitive - conflict_removal_only | +0.59 | [-0.94, 2.12] | 4/5 | 0.4375 | +1.18 | +1.83;-1.39;+1.38;+0.43;+0.70 |
| pre_admission_competitive - count_matched_score | +0.27 | [-1.31, 1.86] | 3/5 | 0.6250 | +0.14 | -0.08;-1.70;+1.74;+0.79;+0.61 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | -0.32 | [-1.93, 1.28] | 3/5 | 0.8125 | -0.06 | +1.13;-1.66;-1.71;+0.43;+0.20 |
| pre_admission_competitive - post_admission_min_score | -0.34 | [-1.93, 1.25] | 3/5 | 0.8125 | -0.10 | +1.13;-1.66;-1.71;+0.43;+0.09 |
| pre_admission_competitive - post_admission_min_score_refill | +0.61 | [-1.35, 2.58] | 4/5 | 0.4375 | +0.58 | +1.13;-1.66;+2.73;+0.43;+0.44 |
| pre_admission_competitive - quota_preserving_competitive | +0.61 | [-1.35, 2.58] | 4/5 | 0.4375 | +0.58 | +1.13;-1.66;+2.73;+0.43;+0.44 |
| pre_admission_competitive - random_removal_seed0 | +1.11 | [-1.94, 4.16] | 4/5 | 0.4375 | +1.26 | +1.65;-1.83;+4.85;+0.85;+0.03 |
| pre_admission_competitive - random_removal_seed1 | +0.20 | [-1.80, 2.19] | 4/5 | 0.6250 | +0.27 | +1.39;-2.64;+0.72;+0.68;+0.83 |
| pre_admission_competitive - random_removal_seed2 | +0.64 | [-1.13, 2.41] | 4/5 | 0.4375 | +0.62 | +0.99;-1.63;+2.23;+0.42;+1.20 |
| pre_admission_competitive - random_removal_seed3 | +0.48 | [-1.02, 1.98] | 4/5 | 0.4375 | +0.49 | +0.38;-1.32;+2.05;+0.80;+0.50 |
| pre_admission_competitive - random_removal_seed4 | +0.86 | [-0.97, 2.68] | 4/5 | 0.3125 | +0.93 | +1.41;-1.41;+2.64;+0.68;+0.96 |
| pre_admission_competitive - seeds_only | +0.75 | [-1.44, 2.93] | 3/5 | 0.4375 | -0.50 | +2.61;-1.57;+1.31;+1.96;-0.57 |
| class_count_matched_independent - budget_proportional_independent | +0.26 | [-1.43, 1.96] | 3/5 | 0.6250 | +0.44 | +0.54;-1.75;+2.01;+0.63;-0.12 |
| class_count_matched_independent - budget_uniform_independent | +0.05 | [-1.36, 1.46] | 2/5 | 1.0000 | +0.45 | +1.80;-1.23;-0.50;+0.39;-0.20 |
| class_count_matched_independent - budget_uncontested_independent | -0.11 | [-0.86, 0.63] | 2/5 | 0.6250 | +0.06 | -0.04;-1.09;+0.57;+0.01;-0.01 |

### E1 / RF / confirmation / MUUFL / rho 0.10

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| count_matched_score | 54.10 | 56.57 | 5 | 2455 | 72.80 | 100.00 |
| budget_uncontested_independent | 52.30 | 52.62 | 5 | 2455 | 72.90 | 100.00 |
| fixed_ids_independent_labels | 51.96 | 55.63 | 4 | 2485 | 74.42 | 100.00 |
| random_removal_seed4 | 51.85 | 56.25 | 5 | 2455 | 70.99 | 100.00 |
| seeds_only | 51.79 | 60.47 | 5 | 0 |  |  |
| class_count_matched_independent | 51.61 | 55.61 | 4 | 2485 | 74.21 | 100.00 |
| random_removal_seed0 | 51.53 | 55.59 | 5 | 2455 | 70.79 | 100.00 |
| post_admission_min_score | 51.44 | 55.71 | 5 | 3673 | 70.93 | 100.00 |
| budget_proportional_independent | 51.23 | 55.91 | 5 | 2455 | 75.34 | 100.00 |
| independent | 51.18 | 53.81 | 5 | 3673 | 67.23 | 100.00 |
| random_removal_seed1 | 51.01 | 54.91 | 5 | 2455 | 71.16 | 100.00 |
| random_removal_seed2 | 50.78 | 56.08 | 5 | 2455 | 71.15 | 100.00 |
| conflict_removal_only | 50.61 | 54.08 | 5 | 1055 | 76.19 | 100.00 |
| random_removal_seed3 | 50.59 | 55.71 | 5 | 2455 | 70.93 | 100.00 |
| post_admission_min_score_refill | 50.41 | 54.46 | 5 | 4090 | 67.20 | 100.00 |
| pre_admission_competitive | 50.11 | 55.89 | 5 | 2455 | 75.29 | 100.00 |
| quota_preserving_competitive | 49.98 | 54.39 | 5 | 4090 | 67.27 | 100.00 |
| budget_uniform_independent | 46.11 | 54.22 | 5 | 2455 | 72.69 | 100.00 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | -1.12 | [-5.89, 3.65] | 3/5 | 0.8125 | -0.01 | -7.92;+0.90;+0.20;+1.36;-0.15 |
| pre_admission_competitive - budget_uncontested_independent | -2.19 | [-6.50, 2.13] | 2/5 | 0.3125 | +3.27 | -6.00;-5.36;+1.58;+0.89;-2.05 |
| pre_admission_competitive - budget_uniform_independent | +4.00 | [-0.83, 8.84] | 5/5 | 0.0625 | +1.67 | +6.95;+0.74;+0.45;+2.69;+9.19 |
| pre_admission_competitive - class_count_matched_independent | +0.36 | [-0.81, 1.52] | 1/4 | 1.0000 | +0.02 | +1.45;+0.00;+0.00;-0.03 |
| pre_admission_competitive - conflict_removal_only | -0.50 | [-10.62, 9.61] | 3/5 | 0.8125 | +1.82 | +2.11;-14.35;-0.24;+6.83;+3.13 |
| pre_admission_competitive - count_matched_score | -3.99 | [-10.30, 2.31] | 2/5 | 0.3125 | -0.67 | -11.35;-4.80;+0.32;-5.41;+1.27 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/4 |  | +0.00 | +0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | -1.07 | [-4.13, 1.98] | 2/5 | 0.6250 | +2.09 | -4.53;-2.67;+1.11;+1.00;-0.28 |
| pre_admission_competitive - post_admission_min_score | -1.33 | [-4.39, 1.73] | 1/5 | 0.3125 | +0.18 | -5.32;-1.87;+1.06;-0.17;-0.33 |
| pre_admission_competitive - post_admission_min_score_refill | -0.30 | [-5.10, 4.50] | 2/5 | 1.0000 | +1.44 | +4.20;-6.25;+1.64;-0.90;-0.21 |
| pre_admission_competitive - quota_preserving_competitive | +0.13 | [-6.04, 6.29] | 2/5 | 1.0000 | +1.50 | +6.91;-6.85;+1.74;-0.92;-0.25 |
| pre_admission_competitive - random_removal_seed0 | -1.42 | [-5.22, 2.37] | 2/5 | 0.4375 | +0.31 | -6.55;-0.55;+1.34;-1.56;+0.20 |
| pre_admission_competitive - random_removal_seed1 | -0.90 | [-5.32, 3.53] | 3/5 | 0.8125 | +0.98 | -7.18;+1.37;+0.71;+0.93;-0.32 |
| pre_admission_competitive - random_removal_seed2 | -0.67 | [-2.63, 1.30] | 3/5 | 0.8125 | -0.19 | -3.48;+0.10;+0.20;+0.14;-0.29 |
| pre_admission_competitive - random_removal_seed3 | -0.48 | [-1.62, 0.65] | 1/5 | 0.4375 | +0.18 | -0.61;-1.85;+0.69;-0.49;-0.16 |
| pre_admission_competitive - random_removal_seed4 | -1.74 | [-4.85, 1.37] | 1/5 | 0.1875 | -0.36 | -5.73;-2.06;+1.09;-1.14;-0.88 |
| pre_admission_competitive - seeds_only | -1.68 | [-12.85, 9.50] | 2/5 | 0.8125 | -4.57 | -1.34;-13.80;+6.06;-7.02;+7.72 |
| class_count_matched_independent - budget_proportional_independent | +0.22 | [-1.08, 1.53] | 2/4 | 0.8750 | +0.73 | -0.55;+0.20;+1.36;-0.12 |
| class_count_matched_independent - budget_uniform_independent | +2.91 | [-4.15, 9.97] | 3/4 | 0.3750 | +1.27 | -0.71;+0.45;+2.69;+9.22 |
| class_count_matched_independent - budget_uncontested_independent | -1.59 | [-7.66, 4.48] | 2/4 | 0.6250 | +2.53 | -6.81;+1.58;+0.89;-2.02 |

### E1 / RF / raw_data / MUUFL / rho 0.10

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| budget_uncontested_independent | 57.63 | 52.86 | 5 | 3684 | 72.85 | 75.64 |
| conflict_removal_only | 54.35 | 49.75 | 5 | 1658 | 80.51 | 85.63 |
| pre_admission_competitive | 54.21 | 52.95 | 5 | 3684 | 73.05 | 77.03 |
| fixed_ids_independent_labels | 54.21 | 52.95 | 5 | 3684 | 73.05 | 77.03 |
| class_count_matched_independent | 54.10 | 53.07 | 5 | 3684 | 72.95 | 77.04 |
| seeds_only | 54.10 | 56.63 | 5 | 0 |  |  |
| quota_preserving_competitive | 52.57 | 51.72 | 5 | 6173 | 63.69 | 69.78 |
| budget_proportional_independent | 52.23 | 52.77 | 5 | 3684 | 70.48 | 74.27 |
| random_removal_seed3 | 52.21 | 52.17 | 5 | 3684 | 64.96 | 71.02 |
| random_removal_seed4 | 52.08 | 52.23 | 5 | 3684 | 65.35 | 71.00 |
| independent | 52.04 | 52.55 | 5 | 5787 | 64.40 | 70.78 |
| random_removal_seed1 | 52.04 | 52.55 | 5 | 3684 | 65.05 | 70.90 |
| random_removal_seed2 | 51.82 | 52.31 | 5 | 3684 | 64.96 | 70.55 |
| post_admission_min_score_refill | 51.82 | 51.57 | 5 | 6173 | 63.66 | 69.76 |
| post_admission_min_score | 51.78 | 52.17 | 5 | 5787 | 65.04 | 70.78 |
| count_matched_score | 51.69 | 51.10 | 5 | 3684 | 61.97 | 68.88 |
| random_removal_seed0 | 51.57 | 51.87 | 5 | 3684 | 64.66 | 70.84 |
| budget_uniform_independent | 50.80 | 50.82 | 5 | 3684 | 70.56 | 75.41 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | +1.99 | [-1.47, 5.44] | 4/5 | 0.3125 | +0.18 | +4.42;+1.93;+1.04;+4.67;-2.13 |
| pre_admission_competitive - budget_uncontested_independent | -3.42 | [-8.43, 1.59] | 2/5 | 0.3125 | +0.09 | +0.20;-2.49;-7.35;+0.48;-7.94 |
| pre_admission_competitive - budget_uniform_independent | +3.41 | [-0.31, 7.14] | 4/5 | 0.1250 | +2.13 | +5.95;+3.35;+1.37;+6.75;-0.35 |
| pre_admission_competitive - class_count_matched_independent | +0.11 | [-0.19, 0.41] | 2/5 | 0.5000 | -0.12 | +0.01;+0.00;+0.54;+0.00;+0.00 |
| pre_admission_competitive - conflict_removal_only | -0.14 | [-4.52, 4.23] | 3/5 | 1.0000 | +3.20 | -3.77;-3.93;+1.45;+1.60;+3.94 |
| pre_admission_competitive - count_matched_score | +2.52 | [-8.10, 13.15] | 4/5 | 0.4375 | +1.85 | +0.26;+1.03;-6.65;+1.33;+16.66 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | +2.17 | [-2.07, 6.42] | 4/5 | 0.3125 | +0.40 | +3.82;+0.74;-2.72;+6.39;+2.63 |
| pre_admission_competitive - post_admission_min_score | +2.43 | [-1.91, 6.77] | 4/5 | 0.1875 | +0.78 | +4.20;+0.80;-2.81;+6.13;+3.84 |
| pre_admission_competitive - post_admission_min_score_refill | +2.40 | [-1.96, 6.75] | 4/5 | 0.3125 | +1.38 | +4.36;+1.50;-2.87;+6.50;+2.48 |
| pre_admission_competitive - quota_preserving_competitive | +1.64 | [-3.07, 6.35] | 3/5 | 0.4375 | +1.23 | +4.20;+1.50;-2.60;+6.50;-1.40 |
| pre_admission_competitive - random_removal_seed0 | +2.65 | [-1.79, 7.08] | 4/5 | 0.1875 | +1.08 | +4.13;+2.23;-3.23;+6.20;+3.89 |
| pre_admission_competitive - random_removal_seed1 | +2.17 | [-2.46, 6.81] | 4/5 | 0.1875 | +0.41 | +4.12;+0.67;-3.71;+5.27;+4.52 |
| pre_admission_competitive - random_removal_seed2 | +2.39 | [-1.57, 6.35] | 4/5 | 0.1875 | +0.64 | +3.75;+0.94;-2.39;+5.80;+3.87 |
| pre_admission_competitive - random_removal_seed3 | +2.00 | [-1.88, 5.88] | 4/5 | 0.3125 | +0.78 | +3.41;+1.12;-2.38;+6.13;+1.71 |
| pre_admission_competitive - random_removal_seed4 | +2.13 | [-2.40, 6.66] | 4/5 | 0.3125 | +0.72 | +4.33;+1.05;-3.17;+6.51;+1.92 |
| pre_admission_competitive - seeds_only | +0.11 | [-5.90, 6.13] | 3/5 | 1.0000 | -3.68 | -1.51;+6.24;+1.78;+1.03;-6.97 |
| class_count_matched_independent - budget_proportional_independent | +1.88 | [-1.64, 5.39] | 4/5 | 0.3125 | +0.30 | +4.41;+1.93;+0.50;+4.67;-2.13 |
| class_count_matched_independent - budget_uniform_independent | +3.30 | [-0.54, 7.15] | 4/5 | 0.1250 | +2.24 | +5.94;+3.35;+0.83;+6.75;-0.35 |
| class_count_matched_independent - budget_uncontested_independent | -3.53 | [-8.70, 1.65] | 2/5 | 0.3125 | +0.20 | +0.19;-2.49;-7.89;+0.48;-7.94 |

### E1 / RF / raw_data / Trento / rho 0.05

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| seeds_only | 90.24 | 88.60 | 5 | 0 |  |  |
| count_matched_score | 83.52 | 84.10 | 5 | 1227 | 99.11 | 40.13 |
| budget_uncontested_independent | 83.42 | 83.87 | 5 | 1227 | 99.00 | 40.33 |
| conflict_removal_only | 82.80 | 83.77 | 5 | 1236 | 98.99 | 40.24 |
| post_admission_min_score_refill | 82.75 | 83.69 | 5 | 1241 | 98.95 | 40.18 |
| post_admission_min_score | 82.75 | 83.69 | 5 | 1241 | 98.95 | 40.18 |
| quota_preserving_competitive | 82.75 | 83.69 | 5 | 1241 | 98.95 | 40.18 |
| independent | 82.75 | 83.69 | 5 | 1241 | 98.95 | 40.18 |
| random_removal_seed3 | 82.65 | 83.73 | 5 | 1227 | 98.94 | 40.23 |
| class_count_matched_independent | 82.63 | 83.63 | 5 | 1227 | 98.94 | 40.29 |
| pre_admission_competitive | 82.63 | 83.63 | 5 | 1227 | 98.94 | 40.29 |
| fixed_ids_independent_labels | 82.63 | 83.63 | 5 | 1227 | 98.94 | 40.29 |
| random_removal_seed4 | 82.54 | 83.57 | 5 | 1227 | 98.94 | 40.25 |
| random_removal_seed1 | 82.54 | 83.54 | 5 | 1227 | 99.03 | 40.18 |
| budget_proportional_independent | 82.52 | 83.49 | 5 | 1227 | 98.94 | 40.19 |
| random_removal_seed2 | 82.52 | 83.55 | 5 | 1227 | 98.94 | 40.19 |
| random_removal_seed0 | 82.49 | 83.60 | 5 | 1227 | 98.94 | 40.18 |
| budget_uniform_independent | 82.34 | 83.06 | 5 | 1227 | 98.94 | 40.26 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | +0.11 | [-0.17, 0.39] | 3/5 | 0.4375 | +0.14 | +0.35;-0.16;+0.30;+0.15;-0.09 |
| pre_admission_competitive - budget_uncontested_independent | -0.79 | [-1.21, -0.37] | 0/5 | 0.0625 | -0.24 | -0.82;-1.07;-0.31;-0.61;-1.13 |
| pre_admission_competitive - budget_uniform_independent | +0.29 | [-0.71, 1.29] | 2/5 | 1.0000 | +0.57 | +0.35;-0.16;+1.65;-0.01;-0.37 |
| pre_admission_competitive - class_count_matched_independent | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - conflict_removal_only | -0.17 | [-0.33, -0.02] | 1/5 | 0.1250 | -0.15 | +0.04;-0.20;-0.27;-0.17;-0.26 |
| pre_admission_competitive - count_matched_score | -0.88 | [-1.77, 0.00] | 0/5 | 0.0625 | -0.48 | -0.82;-1.07;-0.22;-0.31;-2.00 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | -0.11 | [-0.26, 0.03] | 1/5 | 0.1250 | -0.06 | +0.04;-0.21;-0.08;-0.07;-0.26 |
| pre_admission_competitive - post_admission_min_score | -0.11 | [-0.26, 0.03] | 1/5 | 0.1250 | -0.06 | +0.04;-0.21;-0.08;-0.07;-0.26 |
| pre_admission_competitive - post_admission_min_score_refill | -0.11 | [-0.26, 0.03] | 1/5 | 0.1250 | -0.06 | +0.04;-0.21;-0.08;-0.07;-0.26 |
| pre_admission_competitive - quota_preserving_competitive | -0.11 | [-0.26, 0.03] | 1/5 | 0.1250 | -0.06 | +0.04;-0.21;-0.08;-0.07;-0.26 |
| pre_admission_competitive - random_removal_seed0 | +0.14 | [-0.27, 0.55] | 3/5 | 0.4375 | +0.02 | +0.48;-0.06;+0.23;-0.33;+0.39 |
| pre_admission_competitive - random_removal_seed1 | +0.09 | [-0.29, 0.47] | 3/5 | 0.8125 | +0.09 | +0.51;-0.18;+0.23;-0.24;+0.12 |
| pre_admission_competitive - random_removal_seed2 | +0.11 | [-0.36, 0.59] | 2/5 | 0.8125 | +0.08 | +0.61;-0.21;+0.42;-0.23;-0.02 |
| pre_admission_competitive - random_removal_seed3 | -0.01 | [-0.31, 0.28] | 2/5 | 0.8125 | -0.10 | +0.36;-0.12;+0.01;-0.27;-0.06 |
| pre_admission_competitive - random_removal_seed4 | +0.09 | [-0.32, 0.49] | 3/5 | 0.6250 | +0.06 | +0.58;-0.22;-0.17;+0.02;+0.22 |
| pre_admission_competitive - seeds_only | -7.61 | [-12.15, -3.07] | 0/5 | 0.0625 | -4.97 | -7.72;-5.49;-9.66;-12.33;-2.86 |
| class_count_matched_independent - budget_proportional_independent | +0.11 | [-0.17, 0.39] | 3/5 | 0.4375 | +0.14 | +0.35;-0.16;+0.30;+0.15;-0.09 |
| class_count_matched_independent - budget_uniform_independent | +0.29 | [-0.71, 1.29] | 2/5 | 1.0000 | +0.57 | +0.35;-0.16;+1.65;-0.01;-0.37 |
| class_count_matched_independent - budget_uncontested_independent | -0.79 | [-1.21, -0.37] | 0/5 | 0.0625 | -0.24 | -0.82;-1.07;-0.31;-0.61;-1.13 |

### E1 / RF / raw_data / Trento / rho 0.10

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| seeds_only | 90.24 | 88.60 | 5 | 0 |  |  |
| count_matched_score | 83.24 | 84.52 | 5 | 2453 | 98.91 | 39.95 |
| budget_uncontested_independent | 82.94 | 84.47 | 5 | 2453 | 98.88 | 40.04 |
| pre_admission_competitive | 82.87 | 84.39 | 5 | 2453 | 98.86 | 40.01 |
| fixed_ids_independent_labels | 82.87 | 84.39 | 5 | 2453 | 98.86 | 40.01 |
| class_count_matched_independent | 82.87 | 84.39 | 5 | 2453 | 98.86 | 40.01 |
| budget_proportional_independent | 82.81 | 84.36 | 5 | 2453 | 98.82 | 39.93 |
| random_removal_seed4 | 82.76 | 84.30 | 5 | 2453 | 98.80 | 39.90 |
| budget_uniform_independent | 82.75 | 84.35 | 5 | 2453 | 98.81 | 39.99 |
| conflict_removal_only | 82.70 | 84.28 | 5 | 2467 | 98.90 | 39.95 |
| random_removal_seed2 | 82.69 | 84.21 | 5 | 2453 | 98.82 | 39.84 |
| random_removal_seed0 | 82.67 | 84.32 | 5 | 2453 | 98.80 | 39.86 |
| random_removal_seed1 | 82.67 | 84.30 | 5 | 2453 | 98.84 | 39.80 |
| random_removal_seed3 | 82.65 | 84.29 | 5 | 2453 | 98.82 | 39.80 |
| post_admission_min_score_refill | 82.61 | 84.23 | 5 | 2480 | 98.82 | 39.88 |
| post_admission_min_score | 82.61 | 84.23 | 5 | 2480 | 98.82 | 39.88 |
| independent | 82.61 | 84.23 | 5 | 2480 | 98.82 | 39.88 |
| quota_preserving_competitive | 82.61 | 84.23 | 5 | 2480 | 98.82 | 39.88 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | +0.06 | [-0.14, 0.25] | 3/5 | 0.3125 | +0.02 | -0.13;-0.11;+0.15;+0.19;+0.17 |
| pre_admission_competitive - budget_uncontested_independent | -0.07 | [-0.39, 0.26] | 1/5 | 0.6250 | -0.09 | +0.00;-0.03;-0.13;-0.45;+0.28 |
| pre_admission_competitive - budget_uniform_independent | +0.12 | [-0.11, 0.34] | 3/5 | 0.2500 | +0.04 | -0.13;+0.19;+0.18;+0.00;+0.34 |
| pre_admission_competitive - class_count_matched_independent | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - conflict_removal_only | +0.17 | [-0.03, 0.38] | 4/5 | 0.1250 | +0.11 | +0.35;+0.33;+0.02;-0.01;+0.18 |
| pre_admission_competitive - count_matched_score | -0.37 | [-1.06, 0.32] | 2/5 | 0.6250 | -0.14 | -1.01;-0.95;-0.02;+0.06;+0.06 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | +0.26 | [0.07, 0.45] | 5/5 | 0.0625 | +0.16 | +0.35;+0.26;+0.08;+0.16;+0.47 |
| pre_admission_competitive - post_admission_min_score | +0.26 | [0.07, 0.45] | 5/5 | 0.0625 | +0.16 | +0.35;+0.26;+0.08;+0.16;+0.47 |
| pre_admission_competitive - post_admission_min_score_refill | +0.26 | [0.07, 0.45] | 5/5 | 0.0625 | +0.16 | +0.35;+0.26;+0.08;+0.16;+0.47 |
| pre_admission_competitive - quota_preserving_competitive | +0.26 | [0.07, 0.45] | 5/5 | 0.0625 | +0.16 | +0.35;+0.26;+0.08;+0.16;+0.47 |
| pre_admission_competitive - random_removal_seed0 | +0.20 | [-0.11, 0.50] | 4/5 | 0.1250 | +0.07 | -0.09;+0.17;+0.24;+0.09;+0.58 |
| pre_admission_competitive - random_removal_seed1 | +0.20 | [-0.01, 0.41] | 4/5 | 0.1250 | +0.08 | +0.19;+0.43;-0.05;+0.24;+0.19 |
| pre_admission_competitive - random_removal_seed2 | +0.18 | [0.01, 0.34] | 5/5 | 0.0625 | +0.18 | +0.04;+0.05;+0.22;+0.36;+0.20 |
| pre_admission_competitive - random_removal_seed3 | +0.22 | [0.07, 0.36] | 5/5 | 0.0625 | +0.10 | +0.11;+0.20;+0.12;+0.25;+0.40 |
| pre_admission_competitive - random_removal_seed4 | +0.11 | [0.04, 0.19] | 5/5 | 0.0625 | +0.08 | +0.02;+0.11;+0.18;+0.14;+0.13 |
| pre_admission_competitive - seeds_only | -7.37 | [-9.77, -4.98] | 0/5 | 0.0625 | -4.21 | -8.76;-6.28;-8.24;-9.07;-4.52 |
| class_count_matched_independent - budget_proportional_independent | +0.06 | [-0.14, 0.25] | 3/5 | 0.3125 | +0.02 | -0.13;-0.11;+0.15;+0.19;+0.17 |
| class_count_matched_independent - budget_uniform_independent | +0.12 | [-0.11, 0.34] | 3/5 | 0.2500 | +0.04 | -0.13;+0.19;+0.18;+0.00;+0.34 |
| class_count_matched_independent - budget_uncontested_independent | -0.07 | [-0.39, 0.26] | 1/5 | 0.6250 | -0.09 | +0.00;-0.03;-0.13;-0.45;+0.28 |

### E1 / SVM / original / MUUFL / rho 0.05

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| seeds_only | 58.67 | 59.64 | 5 | 0 |  |  |
| budget_uncontested_independent | 57.14 | 55.76 | 5 | 1245 | 75.44 | 100.00 |
| conflict_removal_only | 56.41 | 57.39 | 5 | 640 | 84.71 | 100.00 |
| random_removal_seed2 | 56.03 | 55.87 | 5 | 1245 | 72.92 | 100.00 |
| count_matched_score | 55.94 | 56.40 | 5 | 1245 | 72.22 | 100.00 |
| random_removal_seed4 | 55.36 | 56.72 | 5 | 1245 | 73.81 | 100.00 |
| fixed_ids_independent_labels | 54.84 | 56.87 | 5 | 1245 | 75.16 | 100.00 |
| pre_admission_competitive | 54.84 | 56.87 | 5 | 1245 | 75.16 | 100.00 |
| budget_proportional_independent | 54.74 | 57.96 | 5 | 1245 | 75.44 | 100.00 |
| post_admission_min_score_refill | 54.44 | 55.27 | 5 | 1969 | 72.98 | 100.00 |
| class_count_matched_independent | 54.40 | 56.72 | 5 | 1245 | 75.17 | 100.00 |
| quota_preserving_competitive | 54.37 | 55.26 | 5 | 1969 | 72.97 | 100.00 |
| independent | 54.33 | 55.32 | 5 | 1935 | 73.38 | 100.00 |
| post_admission_min_score | 54.32 | 55.14 | 5 | 1935 | 73.43 | 100.00 |
| random_removal_seed0 | 54.21 | 55.70 | 5 | 1245 | 73.06 | 100.00 |
| budget_uniform_independent | 53.78 | 56.53 | 5 | 1245 | 75.26 | 100.00 |
| random_removal_seed3 | 53.70 | 56.12 | 5 | 1245 | 73.80 | 100.00 |
| random_removal_seed1 | 53.59 | 55.25 | 5 | 1245 | 73.64 | 100.00 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | +0.10 | [-2.54, 2.74] | 3/5 | 1.0000 | -1.09 | +0.17;-0.93;+1.51;+2.61;-2.85 |
| pre_admission_competitive - budget_uncontested_independent | -2.30 | [-7.89, 3.30] | 1/5 | 0.3125 | +1.11 | +1.46;-0.23;-10.05;-0.67;-2.00 |
| pre_admission_competitive - budget_uniform_independent | +1.07 | [-1.60, 3.74] | 3/5 | 0.3125 | +0.34 | +2.41;-1.10;+3.85;+1.16;-1.00 |
| pre_admission_competitive - class_count_matched_independent | +0.45 | [-0.74, 1.63] | 2/5 | 0.5000 | +0.16 | +0.00;+0.00;+2.15;+0.00;+0.07 |
| pre_admission_competitive - conflict_removal_only | -1.56 | [-4.67, 1.55] | 1/5 | 0.1875 | -0.51 | +2.06;-3.11;-2.85;-0.01;-3.91 |
| pre_admission_competitive - count_matched_score | -1.10 | [-6.67, 4.48] | 3/5 | 1.0000 | +0.47 | +0.21;+2.36;-8.88;+1.42;-0.60 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | +0.52 | [-2.36, 3.39] | 4/5 | 0.4375 | +1.55 | +3.31;+0.74;-3.10;+1.20;+0.44 |
| pre_admission_competitive - post_admission_min_score | +0.52 | [-2.40, 3.45] | 4/5 | 0.4375 | +1.74 | +3.44;+0.74;-3.10;+1.20;+0.34 |
| pre_admission_competitive - post_admission_min_score_refill | +0.41 | [-2.63, 3.45] | 4/5 | 0.6250 | +1.60 | +3.37;+0.75;-3.38;+1.20;+0.08 |
| pre_admission_competitive - quota_preserving_competitive | +0.47 | [-2.56, 3.50] | 4/5 | 0.6250 | +1.62 | +3.37;+0.75;-3.38;+1.20;+0.41 |
| pre_admission_competitive - random_removal_seed0 | +0.64 | [-2.02, 3.29] | 4/5 | 0.4375 | +1.17 | +3.20;+0.90;-2.76;+0.99;+0.84 |
| pre_admission_competitive - random_removal_seed1 | +1.26 | [-0.42, 2.93] | 4/5 | 0.1875 | +1.62 | +2.39;+0.34;+2.84;+1.07;-0.36 |
| pre_admission_competitive - random_removal_seed2 | -1.19 | [-4.93, 2.55] | 1/5 | 0.4375 | +1.00 | +3.15;-0.64;-5.04;-0.76;-2.65 |
| pre_admission_competitive - random_removal_seed3 | +1.14 | [-1.27, 3.55] | 4/5 | 0.3125 | +0.75 | +4.34;+0.52;+1.29;+0.38;-0.82 |
| pre_admission_competitive - random_removal_seed4 | -0.52 | [-4.88, 3.85] | 3/5 | 1.0000 | +0.15 | +4.07;+0.10;-4.52;+1.25;-3.49 |
| pre_admission_competitive - seeds_only | -3.82 | [-6.53, -1.12] | 0/5 | 0.0625 | -2.77 | -1.51;-1.99;-4.59;-4.10;-6.92 |
| class_count_matched_independent - budget_proportional_independent | -0.34 | [-2.83, 2.14] | 2/5 | 0.6250 | -1.24 | +0.17;-0.93;-0.64;+2.61;-2.92 |
| class_count_matched_independent - budget_uniform_independent | +0.62 | [-1.39, 2.63] | 3/5 | 0.3125 | +0.19 | +2.41;-1.10;+1.70;+1.16;-1.07 |
| class_count_matched_independent - budget_uncontested_independent | -2.74 | [-9.49, 4.01] | 1/5 | 0.3125 | +0.95 | +1.46;-0.23;-12.20;-0.67;-2.08 |

### E1 / SVM / original / MUUFL / rho 0.10

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| seeds_only | 58.67 | 59.64 | 5 | 0 |  |  |
| budget_uncontested_independent | 56.04 | 53.99 | 5 | 2484 | 72.48 | 100.00 |
| count_matched_score | 54.76 | 55.04 | 5 | 2484 | 64.54 | 100.00 |
| conflict_removal_only | 54.70 | 54.60 | 5 | 1283 | 80.86 | 100.00 |
| pre_admission_competitive | 54.52 | 55.06 | 5 | 2484 | 72.96 | 100.00 |
| fixed_ids_independent_labels | 54.52 | 55.06 | 5 | 2484 | 72.96 | 100.00 |
| budget_proportional_independent | 53.55 | 55.39 | 5 | 2484 | 72.46 | 100.00 |
| random_removal_seed0 | 52.80 | 54.44 | 5 | 2484 | 66.09 | 100.00 |
| class_count_matched_independent | 52.79 | 54.56 | 5 | 2484 | 72.92 | 100.00 |
| random_removal_seed1 | 52.47 | 54.49 | 5 | 2484 | 66.19 | 100.00 |
| independent | 52.45 | 54.11 | 5 | 3719 | 65.94 | 100.00 |
| post_admission_min_score | 52.39 | 54.19 | 5 | 3719 | 66.31 | 100.00 |
| budget_uniform_independent | 52.04 | 54.37 | 5 | 2484 | 71.28 | 100.00 |
| random_removal_seed2 | 51.89 | 54.01 | 5 | 2484 | 66.40 | 100.00 |
| post_admission_min_score_refill | 51.84 | 53.39 | 5 | 3933 | 64.69 | 100.00 |
| quota_preserving_competitive | 51.81 | 53.52 | 5 | 3933 | 64.74 | 100.00 |
| random_removal_seed3 | 51.67 | 54.32 | 5 | 2484 | 66.69 | 100.00 |
| random_removal_seed4 | 51.40 | 54.03 | 5 | 2484 | 66.41 | 100.00 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | +0.97 | [-0.83, 2.76] | 3/5 | 0.3125 | -0.33 | +2.44;-0.05;+2.19;+1.18;-0.93 |
| pre_admission_competitive - budget_uncontested_independent | -1.52 | [-5.98, 2.95] | 2/5 | 0.6250 | +1.08 | +2.23;-0.81;-4.23;+1.38;-6.15 |
| pre_admission_competitive - budget_uniform_independent | +2.48 | [-0.94, 5.90] | 4/5 | 0.1875 | +0.69 | +4.08;+0.53;+5.99;+2.72;-0.93 |
| pre_admission_competitive - class_count_matched_independent | +1.74 | [-2.72, 6.20] | 2/5 | 0.5000 | +0.50 | +0.00;+0.00;+8.15;+0.00;+0.53 |
| pre_admission_competitive - conflict_removal_only | -0.18 | [-5.65, 5.29] | 2/5 | 1.0000 | +0.46 | +2.40;-2.74;+5.77;-0.82;-5.51 |
| pre_admission_competitive - count_matched_score | -0.24 | [-2.86, 2.38] | 2/5 | 0.8125 | +0.03 | +2.69;+0.97;-2.77;-1.24;-0.84 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | +2.07 | [-0.42, 4.57] | 5/5 | 0.0625 | +0.96 | +4.74;+0.28;+2.03;+3.31;+0.01 |
| pre_admission_competitive - post_admission_min_score | +2.13 | [-0.24, 4.49] | 5/5 | 0.0625 | +0.88 | +4.96;+0.44;+1.79;+2.99;+0.47 |
| pre_admission_competitive - post_admission_min_score_refill | +2.68 | [0.66, 4.70] | 5/5 | 0.0625 | +1.67 | +5.02;+0.74;+1.74;+3.34;+2.57 |
| pre_admission_competitive - quota_preserving_competitive | +2.71 | [0.79, 4.63] | 5/5 | 0.0625 | +1.55 | +4.83;+0.74;+1.83;+3.34;+2.81 |
| pre_admission_competitive - random_removal_seed0 | +1.72 | [-0.56, 3.99] | 5/5 | 0.0625 | +0.63 | +4.72;+0.45;+0.07;+1.83;+1.53 |
| pre_admission_competitive - random_removal_seed1 | +2.06 | [-0.33, 4.44] | 5/5 | 0.0625 | +0.57 | +4.82;+0.07;+0.38;+2.56;+2.46 |
| pre_admission_competitive - random_removal_seed2 | +2.63 | [0.51, 4.74] | 4/5 | 0.1250 | +1.05 | +4.06;-0.06;+2.96;+2.13;+4.04 |
| pre_admission_competitive - random_removal_seed3 | +2.85 | [-0.54, 6.24] | 4/5 | 0.1250 | +0.75 | +4.94;-0.23;+6.10;+2.91;+0.53 |
| pre_admission_competitive - random_removal_seed4 | +3.12 | [-1.65, 7.89] | 4/5 | 0.1875 | +1.04 | +4.21;+0.13;+9.21;+2.26;-0.21 |
| pre_admission_competitive - seeds_only | -4.14 | [-10.17, 1.88] | 1/5 | 0.1250 | -4.57 | -2.07;-2.16;+1.83;-9.12;-9.20 |
| class_count_matched_independent - budget_proportional_independent | -0.77 | [-4.80, 3.26] | 2/5 | 0.8125 | -0.83 | +2.44;-0.05;-5.96;+1.18;-1.46 |
| class_count_matched_independent - budget_uniform_independent | +0.74 | [-2.57, 4.05] | 3/5 | 0.6250 | +0.19 | +4.08;+0.53;-2.16;+2.72;-1.46 |
| class_count_matched_independent - budget_uncontested_independent | -3.25 | [-10.92, 4.41] | 2/5 | 0.6250 | +0.57 | +2.23;-0.81;-12.38;+1.38;-6.68 |

### E1 / SVM / original / MUUFL / rho 0.15

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| seeds_only | 58.67 | 59.64 | 5 | 0 |  |  |
| budget_uncontested_independent | 56.43 | 54.17 | 5 | 3724 | 70.83 | 100.00 |
| conflict_removal_only | 55.52 | 56.21 | 5 | 1942 | 77.89 | 100.00 |
| count_matched_score | 55.40 | 55.05 | 5 | 3724 | 61.59 | 100.00 |
| pre_admission_competitive | 53.66 | 54.73 | 5 | 3724 | 70.52 | 100.00 |
| fixed_ids_independent_labels | 53.66 | 54.73 | 5 | 3724 | 70.52 | 100.00 |
| class_count_matched_independent | 53.36 | 54.57 | 5 | 3724 | 70.37 | 100.00 |
| quota_preserving_competitive | 53.22 | 53.51 | 5 | 5898 | 60.73 | 100.00 |
| post_admission_min_score_refill | 53.22 | 53.40 | 5 | 5898 | 60.64 | 100.00 |
| random_removal_seed4 | 53.19 | 54.07 | 5 | 3724 | 62.62 | 100.00 |
| random_removal_seed2 | 53.13 | 53.91 | 5 | 3724 | 62.68 | 100.00 |
| independent | 52.70 | 53.85 | 5 | 5345 | 61.60 | 100.00 |
| random_removal_seed1 | 52.41 | 54.31 | 5 | 3724 | 62.53 | 100.00 |
| random_removal_seed3 | 52.20 | 53.54 | 5 | 3724 | 62.69 | 100.00 |
| post_admission_min_score | 52.17 | 53.76 | 5 | 5345 | 62.70 | 100.00 |
| random_removal_seed0 | 51.90 | 53.36 | 5 | 3724 | 62.84 | 100.00 |
| budget_proportional_independent | 51.82 | 53.82 | 5 | 3724 | 67.41 | 100.00 |
| budget_uniform_independent | 51.76 | 54.14 | 5 | 3724 | 65.94 | 100.00 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | +1.85 | [0.19, 3.50] | 5/5 | 0.0625 | +0.91 | +3.83;+0.36;+2.45;+1.26;+1.33 |
| pre_admission_competitive - budget_uncontested_independent | -2.77 | [-7.39, 1.86] | 2/5 | 0.3125 | +0.56 | +0.97;-2.91;-6.30;+1.01;-6.61 |
| pre_admission_competitive - budget_uniform_independent | +1.91 | [-1.34, 5.16] | 3/5 | 0.3125 | +0.59 | +4.02;-0.27;+4.51;+2.66;-1.38 |
| pre_admission_competitive - class_count_matched_independent | +0.31 | [-0.33, 0.95] | 2/5 | 0.5000 | +0.17 | -0.03;+0.00;+0.40;+0.00;+1.17 |
| pre_admission_competitive - conflict_removal_only | -1.86 | [-6.68, 2.96] | 2/5 | 0.4375 | -1.48 | +0.36;-4.62;+3.21;-1.71;-6.54 |
| pre_admission_competitive - count_matched_score | -1.74 | [-5.65, 2.17] | 2/5 | 0.3125 | -0.32 | +2.58;+0.58;-4.66;-3.21;-3.99 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | +0.96 | [-2.50, 4.42] | 2/5 | 0.8125 | +0.88 | +4.52;-0.72;-1.22;+3.44;-1.21 |
| pre_admission_competitive - post_admission_min_score | +1.49 | [-1.49, 4.47] | 3/5 | 0.4375 | +0.97 | +4.68;-0.70;-0.48;+3.32;+0.63 |
| pre_admission_competitive - post_admission_min_score_refill | +0.45 | [-4.42, 5.32] | 3/5 | 0.8125 | +1.33 | +4.81;+0.41;-4.13;+3.86;-2.70 |
| pre_admission_competitive - quota_preserving_competitive | +0.45 | [-4.38, 5.28] | 3/5 | 0.8125 | +1.22 | +4.72;+0.38;-4.28;+3.85;-2.43 |
| pre_admission_competitive - random_removal_seed0 | +1.77 | [-0.65, 4.19] | 4/5 | 0.1875 | +1.37 | +4.65;+0.33;-0.34;+2.31;+1.91 |
| pre_admission_competitive - random_removal_seed1 | +1.26 | [-1.30, 3.81] | 3/5 | 0.3125 | +0.42 | +4.58;+0.63;-0.44;+1.79;-0.28 |
| pre_admission_competitive - random_removal_seed2 | +0.54 | [-2.49, 3.57] | 2/5 | 1.0000 | +0.82 | +4.47;-1.06;-0.60;+1.31;-1.43 |
| pre_admission_competitive - random_removal_seed3 | +1.46 | [-1.42, 4.34] | 3/5 | 0.6250 | +1.19 | +4.57;-0.21;+0.03;+3.33;-0.40 |
| pre_admission_competitive - random_removal_seed4 | +0.48 | [-2.84, 3.80] | 2/5 | 1.0000 | +0.66 | +3.90;-0.31;-1.09;+2.51;-2.63 |
| pre_admission_competitive - seeds_only | -5.00 | [-11.51, 1.51] | 1/5 | 0.1250 | -4.91 | -2.88;-2.73;+1.42;-10.94;-9.87 |
| class_count_matched_independent - budget_proportional_independent | +1.54 | [-0.33, 3.40] | 5/5 | 0.0625 | +0.75 | +3.86;+0.36;+2.05;+1.26;+0.16 |
| class_count_matched_independent - budget_uniform_independent | +1.60 | [-2.03, 5.23] | 3/5 | 0.3125 | +0.43 | +4.05;-0.27;+4.11;+2.66;-2.55 |
| class_count_matched_independent - budget_uncontested_independent | -3.08 | [-8.22, 2.06] | 2/5 | 0.3125 | +0.39 | +1.00;-2.91;-6.70;+1.01;-7.79 |

### E1 / SVM / original / MUUFL / rho 0.20

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| seeds_only | 58.67 | 59.64 | 5 | 0 |  |  |
| conflict_removal_only | 56.52 | 55.62 | 5 | 2616 | 75.98 | 100.00 |
| budget_uncontested_independent | 56.02 | 53.93 | 5 | 4963 | 69.62 | 100.00 |
| count_matched_score | 55.73 | 55.06 | 5 | 4963 | 60.80 | 100.00 |
| fixed_ids_independent_labels | 54.54 | 55.72 | 4 | 4969 | 70.73 | 100.00 |
| pre_admission_competitive | 54.37 | 54.76 | 5 | 4963 | 68.59 | 100.00 |
| class_count_matched_independent | 53.80 | 54.57 | 5 | 4963 | 68.43 | 100.00 |
| random_removal_seed2 | 52.61 | 52.74 | 5 | 4963 | 61.16 | 100.00 |
| random_removal_seed1 | 52.15 | 53.12 | 5 | 4963 | 61.17 | 100.00 |
| random_removal_seed4 | 52.13 | 53.24 | 5 | 4963 | 61.07 | 100.00 |
| budget_proportional_independent | 52.09 | 53.93 | 5 | 4963 | 64.66 | 100.00 |
| random_removal_seed3 | 51.95 | 52.83 | 5 | 4963 | 60.86 | 100.00 |
| post_admission_min_score | 51.92 | 52.99 | 5 | 6822 | 61.20 | 100.00 |
| independent | 51.74 | 52.96 | 5 | 6822 | 59.72 | 100.00 |
| random_removal_seed0 | 51.72 | 53.03 | 5 | 4963 | 61.25 | 100.00 |
| post_admission_min_score_refill | 51.58 | 51.84 | 5 | 7861 | 58.45 | 100.00 |
| quota_preserving_competitive | 51.55 | 51.85 | 5 | 7861 | 58.61 | 100.00 |
| budget_uniform_independent | 50.90 | 52.90 | 5 | 4963 | 63.27 | 100.00 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | +2.27 | [0.70, 3.85] | 5/5 | 0.0625 | +0.83 | +2.86;+0.34;+3.79;+2.15;+2.23 |
| pre_admission_competitive - budget_uncontested_independent | -1.65 | [-4.79, 1.49] | 2/5 | 0.3125 | +0.83 | +0.23;-1.26;-5.31;+0.98;-2.92 |
| pre_admission_competitive - budget_uniform_independent | +3.46 | [1.21, 5.71] | 5/5 | 0.0625 | +1.86 | +3.87;+1.38;+5.63;+4.59;+1.84 |
| pre_admission_competitive - class_count_matched_independent | +0.57 | [-0.66, 1.79] | 3/5 | 0.6250 | +0.19 | -0.20;-0.07;+0.93;+0.02;+2.14 |
| pre_admission_competitive - conflict_removal_only | -2.15 | [-5.03, 0.73] | 0/5 | 0.0625 | -0.85 | -0.75;-3.63;-0.19;-0.66;-5.51 |
| pre_admission_competitive - count_matched_score | -1.36 | [-5.59, 2.86] | 3/5 | 0.8125 | -0.29 | +1.18;+0.01;-5.90;-3.98;+1.87 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/4 |  | +0.00 | +0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | +2.62 | [-0.78, 6.03] | 4/5 | 0.1875 | +1.81 | +3.62;+1.01;-1.32;+4.42;+5.38 |
| pre_admission_competitive - post_admission_min_score | +2.44 | [-0.80, 5.69] | 4/5 | 0.1875 | +1.77 | +3.97;+0.66;-1.27;+4.15;+4.70 |
| pre_admission_competitive - post_admission_min_score_refill | +2.78 | [0.54, 5.03] | 5/5 | 0.0625 | +2.92 | +4.05;+2.10;+1.50;+5.27;+1.00 |
| pre_admission_competitive - quota_preserving_competitive | +2.82 | [0.52, 5.12] | 5/5 | 0.0625 | +2.92 | +4.17;+2.10;+1.80;+5.28;+0.75 |
| pre_admission_competitive - random_removal_seed0 | +2.65 | [-0.04, 5.34] | 4/5 | 0.1250 | +1.73 | +4.11;+1.09;-0.33;+3.64;+4.74 |
| pre_admission_competitive - random_removal_seed1 | +2.21 | [-0.66, 5.09] | 4/5 | 0.1875 | +1.64 | +4.27;+0.42;-0.90;+3.32;+3.96 |
| pre_admission_competitive - random_removal_seed2 | +1.76 | [-0.66, 4.17] | 4/5 | 0.1875 | +2.03 | +3.45;+0.64;-1.14;+2.92;+2.91 |
| pre_admission_competitive - random_removal_seed3 | +2.42 | [-0.37, 5.21] | 4/5 | 0.1250 | +1.93 | +3.86;+0.62;-0.57;+3.66;+4.53 |
| pre_admission_competitive - random_removal_seed4 | +2.24 | [-0.73, 5.20] | 4/5 | 0.1875 | +1.52 | +4.00;+0.68;-1.06;+2.88;+4.68 |
| pre_admission_competitive - seeds_only | -4.30 | [-11.39, 2.79] | 1/5 | 0.1875 | -4.87 | -4.26;-1.82;+3.49;-11.74;-7.18 |
| class_count_matched_independent - budget_proportional_independent | +1.71 | [-0.01, 3.43] | 5/5 | 0.0625 | +0.64 | +3.05;+0.40;+2.86;+2.13;+0.08 |
| class_count_matched_independent - budget_uniform_independent | +2.90 | [0.14, 5.66] | 4/5 | 0.1250 | +1.67 | +4.06;+1.44;+4.70;+4.57;-0.30 |
| class_count_matched_independent - budget_uncontested_independent | -2.22 | [-6.26, 1.82] | 2/5 | 0.3125 | +0.64 | +0.43;-1.19;-6.24;+0.96;-5.06 |

### E1 / SVM / original / Trento / rho 0.05

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| seeds_only | 90.14 | 90.26 | 5 | 0 |  |  |
| count_matched_score | 89.28 | 89.84 | 5 | 468 | 99.10 | 100.00 |
| budget_uncontested_independent | 88.89 | 89.67 | 5 | 468 | 98.98 | 100.00 |
| conflict_removal_only | 88.33 | 89.66 | 5 | 435 | 99.13 | 100.00 |
| class_count_matched_independent | 87.86 | 88.62 | 5 | 468 | 98.65 | 100.00 |
| pre_admission_competitive | 87.55 | 88.80 | 5 | 468 | 98.69 | 100.00 |
| fixed_ids_independent_labels | 87.55 | 88.80 | 5 | 468 | 98.69 | 100.00 |
| random_removal_seed0 | 86.22 | 87.72 | 5 | 468 | 96.00 | 100.00 |
| random_removal_seed3 | 86.12 | 87.81 | 5 | 468 | 95.92 | 100.00 |
| independent | 86.06 | 87.65 | 5 | 487 | 95.99 | 100.00 |
| post_admission_min_score | 86.06 | 87.65 | 5 | 487 | 95.99 | 100.00 |
| quota_preserving_competitive | 86.06 | 87.64 | 5 | 487 | 95.96 | 100.00 |
| post_admission_min_score_refill | 86.06 | 87.64 | 5 | 487 | 95.96 | 100.00 |
| budget_uniform_independent | 86.02 | 87.70 | 5 | 468 | 95.67 | 100.00 |
| random_removal_seed4 | 86.01 | 87.72 | 5 | 468 | 95.92 | 100.00 |
| budget_proportional_independent | 86.00 | 87.69 | 5 | 468 | 96.09 | 100.00 |
| random_removal_seed1 | 86.00 | 87.64 | 5 | 468 | 96.03 | 100.00 |
| random_removal_seed2 | 86.00 | 87.61 | 5 | 468 | 96.00 | 100.00 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | +1.55 | [-1.13, 4.22] | 2/5 | 0.5000 | +1.11 | +3.41;+4.35;+0.00;+0.00;-0.02 |
| pre_admission_competitive - budget_uncontested_independent | -1.34 | [-3.02, 0.34] | 0/5 | 0.1250 | -0.87 | -2.23;-3.06;+0.00;-0.02;-1.39 |
| pre_admission_competitive - budget_uniform_independent | +1.53 | [-1.10, 4.16] | 3/5 | 0.3750 | +1.10 | +3.34;+4.30;+0.00;+0.02;-0.02 |
| pre_admission_competitive - class_count_matched_independent | -0.31 | [-0.88, 0.26] | 0/5 | 0.5000 | +0.18 | -1.01;-0.55;+0.00;+0.00;+0.00 |
| pre_admission_competitive - conflict_removal_only | -0.78 | [-3.55, 2.00] | 1/5 | 0.6250 | -0.86 | +2.53;-3.31;+0.00;-0.93;-2.18 |
| pre_admission_competitive - count_matched_score | -1.73 | [-4.05, 0.59] | 0/5 | 0.1250 | -1.04 | -4.30;-3.09;+0.00;-0.46;-0.79 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | +1.49 | [-1.11, 4.09] | 2/5 | 0.5000 | +1.16 | +3.11;+4.35;+0.00;+0.00;-0.02 |
| pre_admission_competitive - post_admission_min_score | +1.49 | [-1.11, 4.09] | 2/5 | 0.5000 | +1.16 | +3.11;+4.35;+0.00;+0.00;-0.02 |
| pre_admission_competitive - post_admission_min_score_refill | +1.50 | [-1.11, 4.10] | 2/5 | 0.5000 | +1.16 | +3.14;+4.35;+0.00;+0.00;-0.02 |
| pre_admission_competitive - quota_preserving_competitive | +1.50 | [-1.11, 4.10] | 2/5 | 0.5000 | +1.16 | +3.14;+4.35;+0.00;+0.00;-0.02 |
| pre_admission_competitive - random_removal_seed0 | +1.33 | [-0.94, 3.61] | 2/5 | 0.5000 | +1.08 | +3.36;+3.33;+0.00;+0.00;-0.02 |
| pre_admission_competitive - random_removal_seed1 | +1.55 | [-1.17, 4.27] | 2/5 | 0.5000 | +1.16 | +3.11;+4.63;+0.00;+0.00;+0.00 |
| pre_admission_competitive - random_removal_seed2 | +1.55 | [-1.20, 4.30] | 2/5 | 0.5000 | +1.20 | +2.96;+4.78;+0.00;+0.00;+0.00 |
| pre_admission_competitive - random_removal_seed3 | +1.43 | [-1.06, 3.93] | 2/5 | 0.5000 | +0.99 | +3.01;+4.17;+0.00;+0.00;-0.02 |
| pre_admission_competitive - random_removal_seed4 | +1.54 | [-1.47, 4.56] | 2/5 | 0.5000 | +1.08 | +4.25;+4.12;+0.00;+0.00;-0.66 |
| pre_admission_competitive - seeds_only | -2.59 | [-5.80, 0.62] | 1/5 | 0.1250 | -1.46 | -5.48;-5.01;-1.77;-1.27;+0.60 |
| class_count_matched_independent - budget_proportional_independent | +1.86 | [-1.32, 5.04] | 2/5 | 0.5000 | +0.93 | +4.42;+4.90;+0.00;+0.00;-0.02 |
| class_count_matched_independent - budget_uniform_independent | +1.84 | [-1.30, 4.98] | 3/5 | 0.3750 | +0.92 | +4.35;+4.85;+0.00;+0.02;-0.02 |
| class_count_matched_independent - budget_uncontested_independent | -1.03 | [-2.34, 0.28] | 0/5 | 0.1250 | -1.05 | -1.22;-2.51;+0.00;-0.02;-1.39 |

### E1 / SVM / original / Trento / rho 0.10

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| seeds_only | 90.14 | 90.26 | 5 | 0 |  |  |
| count_matched_score | 89.12 | 89.98 | 5 | 933 | 98.91 | 100.00 |
| conflict_removal_only | 88.23 | 90.10 | 5 | 875 | 99.13 | 100.00 |
| budget_uncontested_independent | 87.98 | 89.43 | 5 | 933 | 98.90 | 100.00 |
| class_count_matched_independent | 87.53 | 89.23 | 5 | 933 | 98.60 | 100.00 |
| pre_admission_competitive | 87.30 | 89.14 | 5 | 933 | 98.62 | 100.00 |
| fixed_ids_independent_labels | 87.30 | 89.14 | 5 | 933 | 98.62 | 100.00 |
| random_removal_seed2 | 85.91 | 88.39 | 5 | 933 | 96.17 | 100.00 |
| random_removal_seed3 | 85.83 | 88.33 | 5 | 933 | 96.01 | 100.00 |
| random_removal_seed0 | 85.83 | 88.37 | 5 | 933 | 95.97 | 100.00 |
| budget_proportional_independent | 85.78 | 88.19 | 5 | 933 | 96.11 | 100.00 |
| random_removal_seed1 | 85.77 | 88.34 | 5 | 933 | 96.15 | 100.00 |
| independent | 85.75 | 88.28 | 5 | 969 | 96.12 | 100.00 |
| post_admission_min_score | 85.75 | 88.28 | 5 | 969 | 96.12 | 100.00 |
| quota_preserving_competitive | 85.73 | 88.24 | 5 | 971 | 95.97 | 100.00 |
| post_admission_min_score_refill | 85.73 | 88.24 | 5 | 971 | 95.97 | 100.00 |
| budget_uniform_independent | 85.69 | 88.29 | 5 | 933 | 95.85 | 100.00 |
| random_removal_seed4 | 85.68 | 88.23 | 5 | 933 | 96.03 | 100.00 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | +1.52 | [-0.59, 3.62] | 3/5 | 0.2500 | +0.95 | +3.26;+3.38;+0.00;-0.02;+0.96 |
| pre_admission_competitive - budget_uncontested_independent | -0.68 | [-1.94, 0.57] | 1/5 | 0.2500 | -0.29 | -1.04;-2.32;+0.00;+0.02;-0.08 |
| pre_admission_competitive - budget_uniform_independent | +1.61 | [-0.65, 3.87] | 4/5 | 0.1250 | +0.85 | +3.94;+3.13;+0.00;+0.02;+0.96 |
| pre_admission_competitive - class_count_matched_independent | -0.23 | [-0.80, 0.34] | 0/5 | 0.5000 | -0.09 | -0.10;-1.04;+0.00;+0.00;+0.00 |
| pre_admission_competitive - conflict_removal_only | -0.93 | [-3.42, 1.56] | 1/5 | 0.6250 | -0.96 | +0.88;-4.35;+0.00;-0.69;-0.48 |
| pre_admission_competitive - count_matched_score | -1.82 | [-4.24, 0.60] | 0/5 | 0.1250 | -0.84 | -4.72;-1.09;+0.00;-2.86;-0.43 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | +1.55 | [-0.62, 3.71] | 4/5 | 0.1250 | +0.86 | +3.89;+2.85;+0.00;+0.03;+0.96 |
| pre_admission_competitive - post_admission_min_score | +1.55 | [-0.62, 3.71] | 4/5 | 0.1250 | +0.86 | +3.89;+2.85;+0.00;+0.03;+0.96 |
| pre_admission_competitive - post_admission_min_score_refill | +1.57 | [-0.59, 3.74] | 4/5 | 0.1250 | +0.90 | +3.52;+3.34;+0.00;+0.03;+0.96 |
| pre_admission_competitive - quota_preserving_competitive | +1.57 | [-0.59, 3.74] | 4/5 | 0.1250 | +0.90 | +3.52;+3.34;+0.00;+0.03;+0.96 |
| pre_admission_competitive - random_removal_seed0 | +1.47 | [-0.55, 3.48] | 4/5 | 0.1250 | +0.77 | +3.51;+2.85;+0.00;+0.03;+0.96 |
| pre_admission_competitive - random_removal_seed1 | +1.53 | [-0.61, 3.67] | 3/5 | 0.2500 | +0.80 | +3.34;+3.39;+0.00;-0.03;+0.96 |
| pre_admission_competitive - random_removal_seed2 | +1.39 | [-0.48, 3.26] | 4/5 | 0.1250 | +0.75 | +3.08;+2.90;+0.00;+0.02;+0.96 |
| pre_admission_competitive - random_removal_seed3 | +1.47 | [-0.64, 3.58] | 4/5 | 0.1250 | +0.81 | +3.90;+2.50;+0.00;+0.02;+0.93 |
| pre_admission_competitive - random_removal_seed4 | +1.62 | [-0.67, 3.92] | 3/5 | 0.2500 | +0.91 | +3.92;+3.24;+0.00;+0.00;+0.96 |
| pre_admission_competitive - seeds_only | -2.84 | [-7.05, 1.37] | 1/5 | 0.1875 | -1.12 | -5.97;-6.37;-1.09;-2.45;+1.69 |
| class_count_matched_independent - budget_proportional_independent | +1.74 | [-0.78, 4.27] | 3/5 | 0.2500 | +1.04 | +3.36;+4.42;+0.00;-0.02;+0.96 |
| class_count_matched_independent - budget_uniform_independent | +1.84 | [-0.78, 4.45] | 4/5 | 0.1250 | +0.94 | +4.04;+4.17;+0.00;+0.02;+0.96 |
| class_count_matched_independent - budget_uncontested_independent | -0.46 | [-1.21, 0.30] | 1/5 | 0.2500 | -0.21 | -0.94;-1.27;+0.00;+0.02;-0.08 |

### E1 / SVM / original / Houston / rho 0.05

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| random_removal_seed0 | 65.18 | 67.41 | 5 | 192 | 91.09 | 100.00 |
| budget_uncontested_independent | 65.11 | 67.43 | 5 | 192 | 90.81 | 100.00 |
| random_removal_seed3 | 65.08 | 67.33 | 5 | 192 | 91.18 | 100.00 |
| pre_admission_competitive | 65.07 | 67.28 | 5 | 192 | 91.65 | 100.00 |
| class_count_matched_independent | 65.07 | 67.28 | 5 | 192 | 91.65 | 100.00 |
| fixed_ids_independent_labels | 65.07 | 67.28 | 5 | 192 | 91.65 | 100.00 |
| random_removal_seed2 | 65.05 | 67.30 | 5 | 192 | 91.19 | 100.00 |
| random_removal_seed1 | 65.05 | 67.31 | 5 | 192 | 91.00 | 100.00 |
| post_admission_min_score | 65.02 | 67.30 | 5 | 222 | 90.57 | 100.00 |
| independent | 65.02 | 67.30 | 5 | 222 | 90.57 | 100.00 |
| post_admission_min_score_refill | 64.99 | 67.29 | 5 | 224 | 90.49 | 100.00 |
| quota_preserving_competitive | 64.99 | 67.29 | 5 | 224 | 90.49 | 100.00 |
| budget_proportional_independent | 64.94 | 67.17 | 5 | 192 | 91.19 | 100.00 |
| conflict_removal_only | 64.94 | 67.21 | 5 | 176 | 90.03 | 100.00 |
| budget_uniform_independent | 64.85 | 67.12 | 5 | 192 | 91.99 | 100.00 |
| count_matched_score | 64.84 | 67.23 | 5 | 192 | 91.27 | 100.00 |
| random_removal_seed4 | 64.66 | 67.00 | 5 | 192 | 90.89 | 100.00 |
| seeds_only | 62.21 | 64.76 | 5 | 0 |  |  |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | +0.13 | [-0.15, 0.40] | 3/5 | 0.3125 | +0.11 | +0.13;+0.07;-0.03;-0.03;+0.50 |
| pre_admission_competitive - budget_uncontested_independent | -0.04 | [-0.23, 0.15] | 2/5 | 0.6250 | -0.15 | +0.10;+0.13;-0.23;-0.10;-0.10 |
| pre_admission_competitive - budget_uniform_independent | +0.22 | [-0.50, 0.94] | 3/5 | 1.0000 | +0.15 | -0.17;+0.03;+0.17;-0.17;+1.23 |
| pre_admission_competitive - class_count_matched_independent | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - conflict_removal_only | +0.13 | [-0.79, 1.05] | 3/5 | 1.0000 | +0.06 | +0.07;+0.10;-0.70;-0.13;+1.33 |
| pre_admission_competitive - count_matched_score | +0.23 | [-1.13, 1.58] | 3/5 | 0.6250 | +0.05 | -1.20;+0.00;+1.86;+0.23;+0.23 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | +0.05 | [-0.48, 0.57] | 2/5 | 1.0000 | -0.02 | -0.07;+0.10;-0.40;-0.13;+0.73 |
| pre_admission_competitive - post_admission_min_score | +0.05 | [-0.48, 0.57] | 2/5 | 1.0000 | -0.02 | -0.07;+0.10;-0.40;-0.13;+0.73 |
| pre_admission_competitive - post_admission_min_score_refill | +0.08 | [-0.40, 0.56] | 2/5 | 1.0000 | -0.01 | -0.07;+0.10;-0.23;-0.13;+0.73 |
| pre_admission_competitive - quota_preserving_competitive | +0.08 | [-0.40, 0.56] | 2/5 | 1.0000 | -0.01 | -0.07;+0.10;-0.23;-0.13;+0.73 |
| pre_admission_competitive - random_removal_seed0 | -0.11 | [-0.59, 0.38] | 2/5 | 0.6250 | -0.14 | -0.10;+0.17;-0.60;-0.37;+0.37 |
| pre_admission_competitive - random_removal_seed1 | +0.02 | [-0.68, 0.72] | 2/5 | 0.8125 | -0.04 | -0.53;+0.03;-0.13;-0.23;+0.96 |
| pre_admission_competitive - random_removal_seed2 | +0.02 | [-0.55, 0.59] | 2/5 | 1.0000 | -0.02 | -0.20;+0.17;-0.47;-0.13;+0.73 |
| pre_admission_competitive - random_removal_seed3 | -0.01 | [-0.74, 0.73] | 3/5 | 0.8125 | -0.06 | -1.00;-0.07;+0.30;+0.23;+0.50 |
| pre_admission_competitive - random_removal_seed4 | +0.41 | [-0.24, 1.05] | 4/5 | 0.3125 | +0.28 | +0.10;+0.13;+0.96;-0.13;+0.96 |
| pre_admission_competitive - seeds_only | +2.86 | [1.28, 4.44] | 5/5 | 0.0625 | +2.51 | +0.77;+4.13;+2.83;+3.49;+3.09 |
| class_count_matched_independent - budget_proportional_independent | +0.13 | [-0.15, 0.40] | 3/5 | 0.3125 | +0.11 | +0.13;+0.07;-0.03;-0.03;+0.50 |
| class_count_matched_independent - budget_uniform_independent | +0.22 | [-0.50, 0.94] | 3/5 | 1.0000 | +0.15 | -0.17;+0.03;+0.17;-0.17;+1.23 |
| class_count_matched_independent - budget_uncontested_independent | -0.04 | [-0.23, 0.15] | 2/5 | 0.6250 | -0.15 | +0.10;+0.13;-0.23;-0.10;-0.10 |

### E1 / SVM / original / Houston / rho 0.10

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| conflict_removal_only | 66.26 | 68.39 | 5 | 345 | 89.45 | 100.00 |
| post_admission_min_score | 65.65 | 67.93 | 5 | 432 | 88.69 | 100.00 |
| random_removal_seed4 | 65.65 | 67.95 | 5 | 375 | 88.34 | 100.00 |
| independent | 65.64 | 67.92 | 5 | 432 | 88.56 | 100.00 |
| pre_admission_competitive | 65.62 | 67.86 | 5 | 375 | 90.30 | 100.00 |
| fixed_ids_independent_labels | 65.62 | 67.86 | 5 | 375 | 90.30 | 100.00 |
| budget_uniform_independent | 65.61 | 67.85 | 5 | 375 | 89.93 | 100.00 |
| post_admission_min_score_refill | 65.59 | 67.91 | 5 | 439 | 88.32 | 100.00 |
| quota_preserving_competitive | 65.59 | 67.91 | 5 | 439 | 88.32 | 100.00 |
| class_count_matched_independent | 65.58 | 67.83 | 5 | 375 | 90.25 | 100.00 |
| budget_proportional_independent | 65.55 | 67.82 | 5 | 375 | 89.13 | 100.00 |
| random_removal_seed2 | 65.52 | 67.80 | 5 | 375 | 88.44 | 100.00 |
| budget_uncontested_independent | 65.48 | 67.78 | 5 | 375 | 89.54 | 100.00 |
| count_matched_score | 65.35 | 67.78 | 5 | 375 | 90.38 | 100.00 |
| random_removal_seed1 | 65.24 | 67.59 | 5 | 375 | 88.67 | 100.00 |
| random_removal_seed3 | 65.22 | 67.57 | 5 | 375 | 88.95 | 100.00 |
| random_removal_seed0 | 65.18 | 67.53 | 5 | 375 | 88.55 | 100.00 |
| seeds_only | 62.21 | 64.76 | 5 | 0 |  |  |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | +0.07 | [-1.06, 1.21] | 1/5 | 0.8750 | +0.04 | -0.93;+0.00;+1.56;-0.07;-0.20 |
| pre_admission_competitive - budget_uncontested_independent | +0.14 | [-0.29, 0.57] | 3/5 | 0.6250 | +0.08 | +0.43;-0.17;-0.23;+0.13;+0.53 |
| pre_admission_competitive - budget_uniform_independent | +0.01 | [-0.91, 0.94] | 3/5 | 0.8750 | +0.01 | -1.20;+0.00;+0.70;+0.03;+0.53 |
| pre_admission_competitive - class_count_matched_independent | +0.04 | [-0.07, 0.15] | 1/5 | 1.0000 | +0.03 | +0.00;+0.00;+0.00;+0.00;+0.20 |
| pre_admission_competitive - conflict_removal_only | -0.64 | [-1.35, 0.08] | 0/5 | 0.0625 | -0.53 | -1.33;-0.17;-0.53;-0.03;-1.13 |
| pre_admission_competitive - count_matched_score | +0.27 | [-1.10, 1.65] | 2/5 | 1.0000 | +0.09 | -0.53;-0.07;+2.00;+0.70;-0.73 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | -0.01 | [-1.15, 1.12] | 2/5 | 1.0000 | -0.06 | -1.33;-0.13;+1.23;-0.03;+0.20 |
| pre_admission_competitive - post_admission_min_score | -0.03 | [-1.16, 1.10] | 2/5 | 1.0000 | -0.07 | -1.33;-0.13;+1.23;-0.03;+0.13 |
| pre_admission_competitive - post_admission_min_score_refill | +0.03 | [-1.26, 1.33] | 2/5 | 1.0000 | -0.05 | -1.33;-0.13;+1.60;-0.03;+0.07 |
| pre_admission_competitive - quota_preserving_competitive | +0.03 | [-1.26, 1.33] | 2/5 | 1.0000 | -0.05 | -1.33;-0.13;+1.60;-0.03;+0.07 |
| pre_admission_competitive - random_removal_seed0 | +0.44 | [-1.69, 2.56] | 2/5 | 1.0000 | +0.33 | -1.13;-0.13;+3.36;-0.17;+0.27 |
| pre_admission_competitive - random_removal_seed1 | +0.39 | [-1.39, 2.16] | 2/5 | 0.8750 | +0.27 | -1.23;-0.07;+2.66;+0.00;+0.57 |
| pre_admission_competitive - random_removal_seed2 | +0.10 | [-1.10, 1.30] | 2/5 | 1.0000 | +0.06 | -1.33;-0.07;+1.16;-0.07;+0.80 |
| pre_admission_competitive - random_removal_seed3 | +0.41 | [-1.43, 2.24] | 3/5 | 0.6250 | +0.30 | -1.16;+0.00;+2.86;+0.20;+0.13 |
| pre_admission_competitive - random_removal_seed4 | -0.03 | [-1.39, 1.33] | 2/5 | 1.0000 | -0.09 | -1.70;-0.07;+1.33;-0.07;+0.37 |
| pre_admission_competitive - seeds_only | +3.41 | [1.64, 5.19] | 5/5 | 0.0625 | +3.10 | +1.30;+3.83;+5.09;+4.03;+2.83 |
| class_count_matched_independent - budget_proportional_independent | +0.03 | [-1.12, 1.19] | 1/5 | 0.8750 | +0.01 | -0.93;+0.00;+1.56;-0.07;-0.40 |
| class_count_matched_independent - budget_uniform_independent | -0.03 | [-0.91, 0.86] | 3/5 | 0.8750 | -0.02 | -1.20;+0.00;+0.70;+0.03;+0.33 |
| class_count_matched_independent - budget_uncontested_independent | +0.10 | [-0.27, 0.47] | 3/5 | 0.6250 | +0.05 | +0.43;-0.17;-0.23;+0.13;+0.33 |

### E1 / SVM / confirmation / MUUFL / rho 0.10

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| seeds_only | 58.61 | 63.30 | 5 | 0 |  |  |
| budget_proportional_independent | 56.95 | 59.55 | 5 | 2455 | 75.34 | 100.00 |
| fixed_ids_independent_labels | 56.63 | 58.59 | 4 | 2485 | 74.42 | 100.00 |
| class_count_matched_independent | 56.50 | 58.45 | 4 | 2485 | 74.21 | 100.00 |
| budget_uncontested_independent | 56.28 | 57.22 | 5 | 2455 | 72.90 | 100.00 |
| random_removal_seed4 | 55.70 | 59.23 | 5 | 2455 | 70.99 | 100.00 |
| pre_admission_competitive | 55.65 | 59.34 | 5 | 2455 | 75.29 | 100.00 |
| conflict_removal_only | 55.63 | 60.17 | 5 | 1055 | 76.19 | 100.00 |
| budget_uniform_independent | 55.51 | 59.30 | 5 | 2455 | 72.69 | 100.00 |
| count_matched_score | 55.33 | 59.48 | 5 | 2455 | 72.80 | 100.00 |
| random_removal_seed1 | 55.24 | 58.54 | 5 | 2455 | 71.16 | 100.00 |
| random_removal_seed2 | 55.09 | 58.54 | 5 | 2455 | 71.15 | 100.00 |
| random_removal_seed3 | 54.94 | 58.64 | 5 | 2455 | 70.93 | 100.00 |
| post_admission_min_score | 54.87 | 58.80 | 5 | 3673 | 70.93 | 100.00 |
| quota_preserving_competitive | 54.66 | 57.90 | 5 | 4090 | 67.27 | 100.00 |
| post_admission_min_score_refill | 54.62 | 57.86 | 5 | 4090 | 67.20 | 100.00 |
| independent | 54.61 | 56.87 | 5 | 3673 | 67.23 | 100.00 |
| random_removal_seed0 | 54.53 | 58.18 | 5 | 2455 | 70.79 | 100.00 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | -1.30 | [-2.96, 0.36] | 0/5 | 0.0625 | -0.20 | -3.54;-0.75;-0.58;-0.17;-1.45 |
| pre_admission_competitive - budget_uncontested_independent | -0.63 | [-3.74, 2.48] | 3/5 | 1.0000 | +2.12 | +0.24;-0.68;+0.49;+1.65;-4.86 |
| pre_admission_competitive - budget_uniform_independent | +0.13 | [-3.01, 3.27] | 3/5 | 1.0000 | +0.05 | +1.05;-1.33;+0.37;+3.64;-3.06 |
| pre_admission_competitive - class_count_matched_independent | +0.14 | [-0.15, 0.43] | 2/4 | 0.5000 | +0.14 | +0.38;+0.00;+0.00;+0.17 |
| pre_admission_competitive - conflict_removal_only | +0.02 | [-6.27, 6.31] | 3/5 | 1.0000 | -0.82 | +1.56;+0.64;-0.82;+6.37;-7.66 |
| pre_admission_competitive - count_matched_score | +0.32 | [-3.88, 4.53] | 3/5 | 1.0000 | -0.13 | -2.90;-3.66;+3.73;+1.56;+2.87 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/4 |  | +0.00 | +0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | +1.03 | [-0.04, 2.11] | 5/5 | 0.0625 | +2.47 | +2.10;+0.24;+0.84;+1.78;+0.21 |
| pre_admission_competitive - post_admission_min_score | +0.78 | [0.40, 1.15] | 5/5 | 0.0625 | +0.54 | +0.93;+0.65;+0.89;+1.09;+0.32 |
| pre_admission_competitive - post_admission_min_score_refill | +1.03 | [-0.36, 2.43] | 4/5 | 0.1250 | +1.48 | +2.90;-0.01;+1.10;+0.81;+0.36 |
| pre_admission_competitive - quota_preserving_competitive | +0.99 | [-0.79, 2.77] | 4/5 | 0.1875 | +1.45 | +3.22;-0.69;+1.24;+0.76;+0.43 |
| pre_admission_competitive - random_removal_seed0 | +1.11 | [0.17, 2.06] | 5/5 | 0.0625 | +1.16 | +0.85;+2.29;+1.43;+0.53;+0.47 |
| pre_admission_competitive - random_removal_seed1 | +0.41 | [-0.93, 1.75] | 3/5 | 0.6250 | +0.80 | -0.06;+0.03;+1.22;+1.78;-0.91 |
| pre_admission_competitive - random_removal_seed2 | +0.56 | [-0.48, 1.59] | 3/5 | 0.3125 | +0.80 | +1.28;+0.74;-0.20;+1.40;-0.43 |
| pre_admission_competitive - random_removal_seed3 | +0.71 | [-0.67, 2.09] | 3/5 | 0.3125 | +0.70 | +0.28;-0.24;+1.06;+2.49;-0.05 |
| pre_admission_competitive - random_removal_seed4 | -0.05 | [-1.43, 1.32] | 3/5 | 1.0000 | +0.12 | +0.15;-1.59;+1.15;+0.75;-0.71 |
| pre_admission_competitive - seeds_only | -2.96 | [-7.79, 1.87] | 1/5 | 0.1875 | -3.96 | -0.39;-7.57;-1.83;+1.42;-6.44 |
| class_count_matched_independent - budget_proportional_independent | -0.88 | [-1.89, 0.14] | 0/4 | 0.1250 | -0.59 | -1.14;-0.58;-0.17;-1.62 |
| class_count_matched_independent - budget_uniform_independent | -0.23 | [-4.97, 4.50] | 2/4 | 1.0000 | -0.26 | -1.71;+0.37;+3.64;-3.23 |
| class_count_matched_independent - budget_uncontested_independent | -0.99 | [-5.62, 3.65] | 2/4 | 0.8750 | +0.34 | -1.06;+0.49;+1.65;-5.03 |

### E1 / SVM / raw_data / MUUFL / rho 0.10

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| seeds_only | 58.67 | 59.64 | 5 | 0 |  |  |
| conflict_removal_only | 54.94 | 55.41 | 5 | 1658 | 80.51 | 85.63 |
| budget_uncontested_independent | 54.85 | 54.31 | 5 | 3684 | 72.85 | 75.64 |
| class_count_matched_independent | 53.21 | 55.26 | 5 | 3684 | 72.95 | 77.04 |
| pre_admission_competitive | 53.09 | 55.31 | 5 | 3684 | 73.05 | 77.03 |
| fixed_ids_independent_labels | 53.09 | 55.31 | 5 | 3684 | 73.05 | 77.03 |
| count_matched_score | 52.79 | 54.04 | 5 | 3684 | 61.97 | 68.88 |
| budget_proportional_independent | 52.75 | 54.96 | 5 | 3684 | 70.48 | 74.27 |
| random_removal_seed3 | 51.62 | 53.23 | 5 | 3684 | 64.96 | 71.02 |
| random_removal_seed4 | 51.56 | 53.82 | 5 | 3684 | 65.35 | 71.00 |
| random_removal_seed2 | 51.19 | 53.88 | 5 | 3684 | 64.96 | 70.55 |
| random_removal_seed1 | 51.14 | 54.06 | 5 | 3684 | 65.05 | 70.90 |
| independent | 51.12 | 53.85 | 5 | 5787 | 64.40 | 70.78 |
| budget_uniform_independent | 50.81 | 53.50 | 5 | 3684 | 70.56 | 75.41 |
| post_admission_min_score | 50.79 | 53.38 | 5 | 5787 | 65.04 | 70.78 |
| post_admission_min_score_refill | 50.61 | 52.98 | 5 | 6173 | 63.66 | 69.76 |
| quota_preserving_competitive | 50.60 | 52.98 | 5 | 6173 | 63.69 | 69.78 |
| random_removal_seed0 | 50.53 | 53.18 | 5 | 3684 | 64.66 | 70.84 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | +0.33 | [-2.34, 3.00] | 2/5 | 1.0000 | +0.35 | +2.75;-0.04;-0.54;+2.10;-2.61 |
| pre_admission_competitive - budget_uncontested_independent | -1.76 | [-6.13, 2.60] | 2/5 | 0.4375 | +1.01 | +1.50;-0.51;-2.49;+0.19;-7.51 |
| pre_admission_competitive - budget_uniform_independent | +2.28 | [-1.37, 5.92] | 4/5 | 0.1875 | +1.81 | +4.25;+0.75;+4.86;+3.67;-2.15 |
| pre_admission_competitive - class_count_matched_independent | -0.12 | [-0.35, 0.11] | 0/5 | 0.5000 | +0.06 | -0.20;+0.00;-0.42;+0.00;+0.00 |
| pre_admission_competitive - conflict_removal_only | -1.86 | [-6.01, 2.30] | 1/5 | 0.3125 | -0.09 | +1.50;-3.27;-0.29;-0.23;-6.99 |
| pre_admission_competitive - count_matched_score | +0.29 | [-4.01, 4.60] | 3/5 | 0.8125 | +1.27 | +3.73;+1.53;-5.29;-0.50;+2.00 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | +1.97 | [-1.26, 5.20] | 4/5 | 0.3125 | +1.47 | +4.29;+0.60;-1.08;+5.05;+0.99 |
| pre_admission_competitive - post_admission_min_score | +2.30 | [-0.51, 5.11] | 5/5 | 0.0625 | +1.93 | +4.65;+0.65;+0.06;+4.82;+1.33 |
| pre_admission_competitive - post_admission_min_score_refill | +2.47 | [-0.54, 5.48] | 4/5 | 0.1250 | +2.33 | +4.78;+1.00;-0.65;+4.96;+2.27 |
| pre_admission_competitive - quota_preserving_competitive | +2.48 | [-0.49, 5.46] | 4/5 | 0.1250 | +2.33 | +4.72;+1.00;-0.61;+4.96;+2.35 |
| pre_admission_competitive - random_removal_seed0 | +2.56 | [-0.05, 5.17] | 5/5 | 0.0625 | +2.13 | +4.72;+0.17;+1.52;+4.83;+1.55 |
| pre_admission_competitive - random_removal_seed1 | +1.94 | [-0.85, 4.74] | 3/5 | 0.3125 | +1.25 | +4.27;-0.10;-0.63;+3.92;+2.26 |
| pre_admission_competitive - random_removal_seed2 | +1.89 | [-0.46, 4.24] | 4/5 | 0.1250 | +1.43 | +3.02;+0.77;-0.75;+4.03;+2.37 |
| pre_admission_competitive - random_removal_seed3 | +1.47 | [-0.79, 3.73] | 5/5 | 0.0625 | +2.09 | +2.88;+0.28;+0.20;+3.95;+0.04 |
| pre_admission_competitive - random_removal_seed4 | +1.53 | [-1.15, 4.20] | 4/5 | 0.3125 | +1.49 | +2.91;+0.20;-0.49;+4.61;+0.41 |
| pre_admission_competitive - seeds_only | -5.58 | [-10.89, -0.27] | 0/5 | 0.0625 | -4.32 | -3.63;-1.83;-2.22;-8.94;-11.29 |
| class_count_matched_independent - budget_proportional_independent | +0.45 | [-2.24, 3.15] | 2/5 | 1.0000 | +0.30 | +2.94;-0.04;-0.12;+2.10;-2.61 |
| class_count_matched_independent - budget_uniform_independent | +2.40 | [-1.40, 6.20] | 4/5 | 0.1875 | +1.75 | +4.44;+0.75;+5.28;+3.67;-2.15 |
| class_count_matched_independent - budget_uncontested_independent | -1.64 | [-6.05, 2.76] | 2/5 | 0.4375 | +0.95 | +1.70;-0.51;-2.07;+0.19;-7.51 |

### E1 / SVM / raw_data / Trento / rho 0.05

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| seeds_only | 90.14 | 90.26 | 5 | 0 |  |  |
| budget_uncontested_independent | 89.17 | 90.36 | 5 | 1227 | 99.00 | 40.33 |
| count_matched_score | 89.16 | 90.37 | 5 | 1227 | 99.11 | 40.13 |
| random_removal_seed1 | 88.13 | 89.75 | 5 | 1227 | 99.03 | 40.18 |
| conflict_removal_only | 88.10 | 89.72 | 5 | 1236 | 98.99 | 40.24 |
| budget_proportional_independent | 88.07 | 89.70 | 5 | 1227 | 98.94 | 40.19 |
| class_count_matched_independent | 88.06 | 89.64 | 5 | 1227 | 98.94 | 40.29 |
| pre_admission_competitive | 88.06 | 89.64 | 5 | 1227 | 98.94 | 40.29 |
| fixed_ids_independent_labels | 88.06 | 89.64 | 5 | 1227 | 98.94 | 40.29 |
| random_removal_seed0 | 88.05 | 89.67 | 5 | 1227 | 98.94 | 40.18 |
| random_removal_seed2 | 88.05 | 89.67 | 5 | 1227 | 98.94 | 40.19 |
| post_admission_min_score_refill | 88.05 | 89.66 | 5 | 1241 | 98.95 | 40.18 |
| independent | 88.05 | 89.66 | 5 | 1241 | 98.95 | 40.18 |
| post_admission_min_score | 88.05 | 89.66 | 5 | 1241 | 98.95 | 40.18 |
| quota_preserving_competitive | 88.05 | 89.66 | 5 | 1241 | 98.95 | 40.18 |
| random_removal_seed4 | 88.04 | 89.66 | 5 | 1227 | 98.94 | 40.25 |
| random_removal_seed3 | 88.04 | 89.66 | 5 | 1227 | 98.94 | 40.23 |
| budget_uniform_independent | 88.00 | 89.61 | 5 | 1227 | 98.94 | 40.26 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | -0.01 | [-0.06, 0.04] | 1/5 | 0.7500 | -0.06 | +0.00;+0.00;-0.07;+0.05;-0.02 |
| pre_admission_competitive - budget_uncontested_independent | -1.11 | [-3.13, 0.90] | 0/5 | 0.0625 | -0.72 | -0.53;-1.03;-0.02;-0.07;-3.92 |
| pre_admission_competitive - budget_uniform_independent | +0.06 | [-0.05, 0.16] | 2/5 | 0.5000 | +0.03 | +0.00;+0.00;+0.13;+0.17;-0.02 |
| pre_admission_competitive - class_count_matched_independent | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - conflict_removal_only | -0.04 | [-0.12, 0.04] | 0/5 | 0.1250 | -0.09 | +0.00;-0.02;-0.15;-0.02;-0.02 |
| pre_admission_competitive - count_matched_score | -1.10 | [-3.17, 0.97] | 1/5 | 0.1875 | -0.73 | -0.53;-1.03;-0.07;+0.10;-3.97 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | +0.01 | [-0.09, 0.11] | 1/5 | 1.0000 | -0.03 | +0.00;+0.00;-0.07;+0.15;-0.02 |
| pre_admission_competitive - post_admission_min_score | +0.01 | [-0.09, 0.11] | 1/5 | 1.0000 | -0.03 | +0.00;+0.00;-0.07;+0.15;-0.02 |
| pre_admission_competitive - post_admission_min_score_refill | +0.01 | [-0.09, 0.11] | 1/5 | 1.0000 | -0.03 | +0.00;+0.00;-0.07;+0.15;-0.02 |
| pre_admission_competitive - quota_preserving_competitive | +0.01 | [-0.09, 0.11] | 1/5 | 1.0000 | -0.03 | +0.00;+0.00;-0.07;+0.15;-0.02 |
| pre_admission_competitive - random_removal_seed0 | +0.01 | [-0.12, 0.14] | 1/5 | 1.0000 | -0.03 | +0.00;+0.00;-0.12;+0.18;-0.02 |
| pre_admission_competitive - random_removal_seed1 | -0.07 | [-0.37, 0.24] | 1/5 | 0.7500 | -0.11 | +0.00;+0.00;-0.48;+0.17;-0.02 |
| pre_admission_competitive - random_removal_seed2 | +0.01 | [-0.11, 0.13] | 1/5 | 1.0000 | -0.04 | +0.00;+0.00;-0.08;+0.17;-0.03 |
| pre_admission_competitive - random_removal_seed3 | +0.02 | [-0.10, 0.15] | 1/5 | 1.0000 | -0.02 | +0.00;+0.00;-0.05;+0.20;-0.03 |
| pre_admission_competitive - random_removal_seed4 | +0.02 | [-0.08, 0.12] | 1/5 | 1.0000 | -0.02 | +0.00;+0.00;-0.05;+0.17;-0.02 |
| pre_admission_competitive - seeds_only | -2.08 | [-3.96, -0.19] | 0/5 | 0.0625 | -0.63 | -4.47;-1.34;-1.77;-0.41;-2.40 |
| class_count_matched_independent - budget_proportional_independent | -0.01 | [-0.06, 0.04] | 1/5 | 0.7500 | -0.06 | +0.00;+0.00;-0.07;+0.05;-0.02 |
| class_count_matched_independent - budget_uniform_independent | +0.06 | [-0.05, 0.16] | 2/5 | 0.5000 | +0.03 | +0.00;+0.00;+0.13;+0.17;-0.02 |
| class_count_matched_independent - budget_uncontested_independent | -1.11 | [-3.13, 0.90] | 0/5 | 0.0625 | -0.72 | -0.53;-1.03;-0.02;-0.07;-3.92 |

### E1 / SVM / raw_data / Trento / rho 0.10

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| seeds_only | 90.14 | 90.26 | 5 | 0 |  |  |
| count_matched_score | 88.58 | 89.60 | 5 | 2453 | 98.91 | 39.95 |
| conflict_removal_only | 87.83 | 89.19 | 5 | 2467 | 98.90 | 39.95 |
| fixed_ids_independent_labels | 87.77 | 88.95 | 5 | 2453 | 98.86 | 40.01 |
| pre_admission_competitive | 87.77 | 88.95 | 5 | 2453 | 98.86 | 40.01 |
| class_count_matched_independent | 87.77 | 88.95 | 5 | 2453 | 98.86 | 40.01 |
| budget_proportional_independent | 87.76 | 88.93 | 5 | 2453 | 98.82 | 39.93 |
| budget_uniform_independent | 87.74 | 88.90 | 5 | 2453 | 98.81 | 39.99 |
| random_removal_seed0 | 87.74 | 88.88 | 5 | 2453 | 98.80 | 39.86 |
| random_removal_seed4 | 87.73 | 88.88 | 5 | 2453 | 98.80 | 39.90 |
| random_removal_seed1 | 87.73 | 88.88 | 5 | 2453 | 98.84 | 39.80 |
| random_removal_seed3 | 87.73 | 88.88 | 5 | 2453 | 98.82 | 39.80 |
| post_admission_min_score_refill | 87.72 | 88.87 | 5 | 2480 | 98.82 | 39.88 |
| independent | 87.72 | 88.87 | 5 | 2480 | 98.82 | 39.88 |
| quota_preserving_competitive | 87.72 | 88.87 | 5 | 2480 | 98.82 | 39.88 |
| post_admission_min_score | 87.72 | 88.87 | 5 | 2480 | 98.82 | 39.88 |
| budget_uncontested_independent | 87.72 | 88.98 | 5 | 2453 | 98.88 | 40.04 |
| random_removal_seed2 | 87.60 | 88.83 | 5 | 2453 | 98.82 | 39.84 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | +0.02 | [-0.03, 0.06] | 2/5 | 0.7500 | +0.02 | +0.00;+0.00;+0.08;+0.02;-0.02 |
| pre_admission_competitive - budget_uncontested_independent | +0.06 | [-0.16, 0.27] | 1/5 | 1.0000 | -0.03 | +0.00;+0.00;-0.03;-0.05;+0.36 |
| pre_admission_competitive - budget_uniform_independent | +0.03 | [-0.06, 0.13] | 2/5 | 0.7500 | +0.05 | +0.00;+0.00;+0.17;+0.02;-0.02 |
| pre_admission_competitive - class_count_matched_independent | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - conflict_removal_only | -0.05 | [-0.66, 0.56] | 2/5 | 1.0000 | -0.24 | +0.00;-0.86;+0.15;-0.02;+0.46 |
| pre_admission_competitive - count_matched_score | -0.81 | [-2.14, 0.52] | 2/5 | 0.3125 | -0.65 | -0.81;-1.08;+0.25;+0.03;-2.45 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | +0.05 | [-0.11, 0.21] | 2/5 | 0.7500 | +0.08 | +0.00;+0.00;+0.28;+0.02;-0.05 |
| pre_admission_competitive - post_admission_min_score | +0.05 | [-0.11, 0.21] | 2/5 | 0.7500 | +0.08 | +0.00;+0.00;+0.28;+0.02;-0.05 |
| pre_admission_competitive - post_admission_min_score_refill | +0.05 | [-0.11, 0.21] | 2/5 | 0.7500 | +0.08 | +0.00;+0.00;+0.28;+0.02;-0.05 |
| pre_admission_competitive - quota_preserving_competitive | +0.05 | [-0.11, 0.21] | 2/5 | 0.7500 | +0.08 | +0.00;+0.00;+0.28;+0.02;-0.05 |
| pre_admission_competitive - random_removal_seed0 | +0.04 | [-0.15, 0.22] | 1/5 | 1.0000 | +0.07 | +0.00;-0.08;+0.30;-0.03;+0.00 |
| pre_admission_competitive - random_removal_seed1 | +0.04 | [-0.07, 0.15] | 2/5 | 0.5000 | +0.07 | +0.00;+0.00;+0.20;+0.02;+0.00 |
| pre_admission_competitive - random_removal_seed2 | +0.17 | [-0.16, 0.49] | 2/5 | 0.5000 | +0.12 | +0.00;+0.00;+0.28;-0.02;+0.58 |
| pre_admission_competitive - random_removal_seed3 | +0.05 | [-0.10, 0.19] | 2/5 | 0.7500 | +0.06 | +0.00;+0.00;+0.25;+0.02;-0.03 |
| pre_admission_competitive - random_removal_seed4 | +0.04 | [-0.11, 0.20] | 1/5 | 1.0000 | +0.06 | +0.00;+0.00;+0.26;-0.03;-0.02 |
| pre_admission_competitive - seeds_only | -2.37 | [-4.35, -0.38] | 0/5 | 0.0625 | -1.31 | -4.50;-2.50;-1.64;-0.20;-2.99 |
| class_count_matched_independent - budget_proportional_independent | +0.02 | [-0.03, 0.06] | 2/5 | 0.7500 | +0.02 | +0.00;+0.00;+0.08;+0.02;-0.02 |
| class_count_matched_independent - budget_uniform_independent | +0.03 | [-0.06, 0.13] | 2/5 | 0.7500 | +0.05 | +0.00;+0.00;+0.17;+0.02;-0.02 |
| class_count_matched_independent - budget_uncontested_independent | +0.06 | [-0.16, 0.27] | 1/5 | 1.0000 | -0.03 | +0.00;+0.00;-0.03;-0.05;+0.36 |

### E2 / RF / original / MUUFL / rho 0.05

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| seeds_only | 54.10 | 56.63 | 5 | 0 |  |  |
| count_matched_score | 51.27 | 51.19 | 5 | 2146 | 82.83 | 100.00 |
| budget_uniform_independent | 50.67 | 53.48 | 5 | 2146 | 73.66 | 100.00 |
| conflict_removal_only | 50.54 | 52.37 | 5 | 1969 | 81.64 | 100.00 |
| class_count_matched_independent | 50.49 | 50.98 | 5 | 2146 | 79.59 | 100.00 |
| fixed_ids_independent_labels | 50.45 | 50.97 | 5 | 2146 | 79.59 | 100.00 |
| pre_admission_competitive | 50.45 | 50.97 | 5 | 2146 | 79.59 | 100.00 |
| quota_preserving_competitive | 50.04 | 52.69 | 5 | 3885 | 74.12 | 100.00 |
| independent | 50.04 | 52.69 | 5 | 3883 | 74.10 | 100.00 |
| post_admission_min_score | 50.04 | 52.82 | 5 | 3883 | 74.16 | 100.00 |
| budget_proportional_independent | 49.52 | 51.44 | 5 | 2146 | 77.62 | 100.00 |
| budget_uncontested_independent | 47.52 | 51.11 | 5 | 2146 | 82.03 | 100.00 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | +0.94 | [-2.00, 3.88] | 2/5 | 0.8125 | -0.47 | +4.17;-0.24;-1.63;+2.59;-0.20 |
| pre_admission_competitive - budget_uncontested_independent | +2.93 | [-1.02, 6.89] | 5/5 | 0.0625 | -0.14 | +0.37;+2.22;+8.46;+2.30;+1.31 |
| pre_admission_competitive - budget_uniform_independent | -0.21 | [-6.96, 6.53] | 2/5 | 0.8125 | -2.51 | +8.33;+1.03;-1.08;-3.47;-5.89 |
| pre_admission_competitive - class_count_matched_independent | -0.04 | [-0.16, 0.08] | 0/5 | 1.0000 | -0.01 | +0.00;-0.21;+0.00;+0.00;+0.00 |
| pre_admission_competitive - conflict_removal_only | -0.09 | [-6.10, 5.93] | 2/5 | 1.0000 | -1.40 | +6.20;-0.53;-7.26;+1.51;-0.34 |
| pre_admission_competitive - count_matched_score | -0.81 | [-4.80, 3.17] | 1/5 | 0.6250 | -0.22 | -0.75;-2.86;-4.17;+4.24;-0.53 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | +0.41 | [-6.08, 6.90] | 3/5 | 1.0000 | -1.72 | +7.35;+3.26;+0.83;-5.16;-4.24 |
| pre_admission_competitive - post_admission_min_score | +0.41 | [-6.10, 6.92] | 3/5 | 1.0000 | -1.85 | +7.35;+3.31;+0.83;-5.21;-4.24 |
| pre_admission_competitive - quota_preserving_competitive | +0.41 | [-6.11, 6.92] | 3/5 | 1.0000 | -1.73 | +7.35;+3.31;+0.83;-5.22;-4.24 |
| pre_admission_competitive - seeds_only | -3.64 | [-9.29, 2.00] | 1/5 | 0.1875 | -5.66 | -1.62;-7.58;+2.86;-8.21;-3.67 |
| class_count_matched_independent - budget_proportional_independent | +0.98 | [-1.93, 3.89] | 2/5 | 0.8125 | -0.46 | +4.17;-0.03;-1.63;+2.59;-0.20 |
| class_count_matched_independent - budget_uniform_independent | -0.17 | [-6.94, 6.59] | 2/5 | 1.0000 | -2.50 | +8.33;+1.24;-1.08;-3.47;-5.89 |
| class_count_matched_independent - budget_uncontested_independent | +2.97 | [-0.97, 6.92] | 5/5 | 0.0625 | -0.14 | +0.37;+2.43;+8.46;+2.30;+1.31 |

### E2 / RF / original / MUUFL / rho 0.10

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| seeds_only | 54.10 | 56.63 | 5 | 0 |  |  |
| fixed_ids_independent_labels | 53.67 | 53.34 | 5 | 4287 | 77.10 | 100.00 |
| pre_admission_competitive | 53.67 | 53.34 | 5 | 4287 | 77.10 | 100.00 |
| class_count_matched_independent | 53.65 | 53.32 | 5 | 4287 | 77.10 | 100.00 |
| conflict_removal_only | 51.25 | 53.79 | 5 | 3379 | 78.48 | 100.00 |
| quota_preserving_competitive | 50.75 | 54.16 | 5 | 7764 | 68.13 | 100.00 |
| post_admission_min_score | 50.49 | 54.03 | 5 | 7751 | 68.19 | 100.00 |
| independent | 50.45 | 54.14 | 5 | 7751 | 68.11 | 100.00 |
| budget_proportional_independent | 49.98 | 52.41 | 5 | 4287 | 73.18 | 100.00 |
| budget_uniform_independent | 49.54 | 53.29 | 5 | 4287 | 67.75 | 100.00 |
| count_matched_score | 49.38 | 52.43 | 5 | 4287 | 79.07 | 100.00 |
| budget_uncontested_independent | 48.77 | 52.68 | 5 | 4287 | 79.72 | 100.00 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | +3.69 | [-1.61, 8.98] | 4/5 | 0.1875 | +0.93 | +7.57;+6.62;+5.26;-2.88;+1.85 |
| pre_admission_competitive - budget_uncontested_independent | +4.90 | [0.26, 9.53] | 5/5 | 0.0625 | +0.66 | +0.21;+4.55;+9.98;+2.89;+6.85 |
| pre_admission_competitive - budget_uniform_independent | +4.13 | [-0.71, 8.96] | 4/5 | 0.1250 | +0.05 | +8.59;+6.82;-1.50;+2.82;+3.90 |
| pre_admission_competitive - class_count_matched_independent | +0.01 | [-0.03, 0.06] | 1/5 | 1.0000 | +0.02 | +0.00;+0.00;+0.00;+0.00;+0.07 |
| pre_admission_competitive - conflict_removal_only | +2.42 | [-2.34, 7.17] | 4/5 | 0.3125 | -0.46 | +5.81;+4.18;-4.07;+3.83;+2.33 |
| pre_admission_competitive - count_matched_score | +4.28 | [-4.81, 13.37] | 3/5 | 0.3125 | +0.91 | -1.52;-1.68;+15.96;+6.42;+2.24 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | +3.21 | [-0.53, 6.96] | 4/5 | 0.1250 | -0.80 | +6.45;+5.46;+1.45;-0.97;+3.68 |
| pre_admission_competitive - post_admission_min_score | +3.17 | [-0.50, 6.85] | 4/5 | 0.1250 | -0.69 | +6.43;+5.26;+1.40;-0.91;+3.68 |
| pre_admission_competitive - quota_preserving_competitive | +2.91 | [-0.44, 6.27] | 4/5 | 0.1250 | -0.82 | +5.51;+5.12;+0.80;-0.61;+3.75 |
| pre_admission_competitive - seeds_only | -0.43 | [-6.55, 5.69] | 2/5 | 0.8125 | -3.29 | -2.65;-4.04;+6.95;-4.64;+2.22 |
| class_count_matched_independent - budget_proportional_independent | +3.67 | [-1.63, 8.97] | 4/5 | 0.1875 | +0.90 | +7.57;+6.62;+5.26;-2.88;+1.77 |
| class_count_matched_independent - budget_uniform_independent | +4.11 | [-0.72, 8.95] | 4/5 | 0.1250 | +0.03 | +8.59;+6.82;-1.50;+2.82;+3.82 |
| class_count_matched_independent - budget_uncontested_independent | +4.88 | [0.26, 9.50] | 5/5 | 0.0625 | +0.64 | +0.21;+4.55;+9.98;+2.89;+6.77 |

### E2 / RF / original / Trento / rho 0.05

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| count_matched_score | 90.38 | 88.58 | 5 | 1208 | 99.47 | 100.00 |
| seeds_only | 90.24 | 88.60 | 5 | 0 |  |  |
| class_count_matched_independent | 89.80 | 87.57 | 5 | 1208 | 99.45 | 100.00 |
| pre_admission_competitive | 89.80 | 87.57 | 5 | 1208 | 99.45 | 100.00 |
| fixed_ids_independent_labels | 89.80 | 87.57 | 5 | 1208 | 99.45 | 100.00 |
| budget_uniform_independent | 89.79 | 87.48 | 5 | 1208 | 99.35 | 100.00 |
| budget_uncontested_independent | 89.69 | 87.52 | 5 | 1208 | 99.44 | 100.00 |
| independent | 89.57 | 87.39 | 5 | 1339 | 99.41 | 100.00 |
| post_admission_min_score | 89.57 | 87.39 | 5 | 1339 | 99.41 | 100.00 |
| conflict_removal_only | 89.57 | 87.39 | 5 | 1339 | 99.41 | 100.00 |
| quota_preserving_competitive | 89.57 | 87.39 | 5 | 1339 | 99.41 | 100.00 |
| budget_proportional_independent | 89.49 | 87.27 | 5 | 1208 | 99.40 | 100.00 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | +0.30 | [-0.09, 0.70] | 4/5 | 0.1250 | +0.30 | -0.02;+0.06;+0.65;+0.19;+0.65 |
| pre_admission_competitive - budget_uncontested_independent | +0.11 | [-0.28, 0.50] | 2/5 | 0.8125 | +0.05 | -0.07;-0.09;+0.11;-0.06;+0.66 |
| pre_admission_competitive - budget_uniform_independent | +0.00 | [-0.35, 0.36] | 3/5 | 1.0000 | +0.09 | -0.07;+0.02;+0.43;-0.37;+0.01 |
| pre_admission_competitive - class_count_matched_independent | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - conflict_removal_only | +0.23 | [-0.10, 0.56] | 4/5 | 0.1875 | +0.18 | -0.13;+0.12;+0.54;+0.18;+0.44 |
| pre_admission_competitive - count_matched_score | -0.59 | [-2.08, 0.91] | 2/5 | 0.4375 | -1.02 | -0.23;+0.23;-2.69;+0.14;-0.38 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | +0.23 | [-0.10, 0.56] | 4/5 | 0.1875 | +0.18 | -0.13;+0.12;+0.54;+0.18;+0.44 |
| pre_admission_competitive - post_admission_min_score | +0.23 | [-0.10, 0.56] | 4/5 | 0.1875 | +0.18 | -0.13;+0.12;+0.54;+0.18;+0.44 |
| pre_admission_competitive - quota_preserving_competitive | +0.23 | [-0.10, 0.56] | 4/5 | 0.1875 | +0.18 | -0.13;+0.12;+0.54;+0.18;+0.44 |
| pre_admission_competitive - seeds_only | -0.45 | [-1.94, 1.05] | 3/5 | 1.0000 | -1.03 | +0.06;+0.24;-2.58;-0.22;+0.27 |
| class_count_matched_independent - budget_proportional_independent | +0.30 | [-0.09, 0.70] | 4/5 | 0.1250 | +0.30 | -0.02;+0.06;+0.65;+0.19;+0.65 |
| class_count_matched_independent - budget_uniform_independent | +0.00 | [-0.35, 0.36] | 3/5 | 1.0000 | +0.09 | -0.07;+0.02;+0.43;-0.37;+0.01 |
| class_count_matched_independent - budget_uncontested_independent | +0.11 | [-0.28, 0.50] | 2/5 | 0.8125 | +0.05 | -0.07;-0.09;+0.11;-0.06;+0.66 |

### E2 / RF / original / Trento / rho 0.10

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| seeds_only | 90.24 | 88.60 | 5 | 0 |  |  |
| count_matched_score | 90.10 | 88.26 | 5 | 2414 | 99.44 | 100.00 |
| budget_uniform_independent | 89.64 | 87.17 | 5 | 2414 | 99.31 | 100.00 |
| budget_uncontested_independent | 89.46 | 87.22 | 5 | 2414 | 99.45 | 100.00 |
| pre_admission_competitive | 89.43 | 87.02 | 5 | 2414 | 99.46 | 100.00 |
| class_count_matched_independent | 89.43 | 87.02 | 5 | 2414 | 99.46 | 100.00 |
| fixed_ids_independent_labels | 89.43 | 87.02 | 5 | 2414 | 99.46 | 100.00 |
| budget_proportional_independent | 89.34 | 87.04 | 5 | 2414 | 99.40 | 100.00 |
| post_admission_min_score | 89.30 | 87.02 | 5 | 2675 | 99.39 | 100.00 |
| independent | 89.30 | 87.02 | 5 | 2675 | 99.39 | 100.00 |
| quota_preserving_competitive | 89.30 | 87.02 | 5 | 2675 | 99.39 | 100.00 |
| conflict_removal_only | 89.29 | 87.01 | 5 | 2675 | 99.39 | 100.00 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | +0.09 | [-0.16, 0.34] | 3/5 | 0.4375 | -0.02 | -0.08;-0.02;+0.11;+0.02;+0.43 |
| pre_admission_competitive - budget_uncontested_independent | -0.02 | [-0.24, 0.19] | 2/5 | 1.0000 | -0.20 | -0.02;-0.30;+0.15;-0.03;+0.08 |
| pre_admission_competitive - budget_uniform_independent | -0.21 | [-0.59, 0.17] | 1/5 | 0.1875 | -0.14 | -0.28;+0.10;-0.12;-0.71;-0.04 |
| pre_admission_competitive - class_count_matched_independent | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - conflict_removal_only | +0.14 | [-0.22, 0.50] | 4/5 | 0.3125 | +0.01 | -0.20;+0.06;+0.25;+0.02;+0.57 |
| pre_admission_competitive - count_matched_score | -0.67 | [-2.25, 0.91] | 2/5 | 0.3125 | -1.24 | -0.22;+0.15;-2.91;+0.02;-0.39 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | +0.14 | [-0.22, 0.49] | 4/5 | 0.3125 | +0.00 | -0.20;+0.06;+0.25;+0.02;+0.56 |
| pre_admission_competitive - post_admission_min_score | +0.14 | [-0.22, 0.49] | 4/5 | 0.3125 | +0.00 | -0.20;+0.06;+0.25;+0.02;+0.56 |
| pre_admission_competitive - quota_preserving_competitive | +0.14 | [-0.22, 0.49] | 4/5 | 0.3125 | +0.00 | -0.20;+0.06;+0.25;+0.02;+0.56 |
| pre_admission_competitive - seeds_only | -0.81 | [-2.28, 0.67] | 1/5 | 0.1250 | -1.58 | +0.14;-0.25;-2.87;-0.52;-0.53 |
| class_count_matched_independent - budget_proportional_independent | +0.09 | [-0.16, 0.34] | 3/5 | 0.4375 | -0.02 | -0.08;-0.02;+0.11;+0.02;+0.43 |
| class_count_matched_independent - budget_uniform_independent | -0.21 | [-0.59, 0.17] | 1/5 | 0.1875 | -0.14 | -0.28;+0.10;-0.12;-0.71;-0.04 |
| class_count_matched_independent - budget_uncontested_independent | -0.02 | [-0.24, 0.19] | 2/5 | 1.0000 | -0.20 | -0.02;-0.30;+0.15;-0.03;+0.08 |

### E2 / RF / original / Houston / rho 0.05

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| seeds_only | 58.70 | 61.86 | 5 | 0 |  |  |
| budget_uniform_independent | 56.80 | 59.22 | 5 | 607 | 94.60 | 100.00 |
| budget_proportional_independent | 55.14 | 57.99 | 5 | 607 | 93.74 | 100.00 |
| class_count_matched_independent | 54.92 | 58.23 | 5 | 607 | 93.67 | 100.00 |
| pre_admission_competitive | 54.92 | 58.23 | 5 | 607 | 93.67 | 100.00 |
| fixed_ids_independent_labels | 54.92 | 58.23 | 5 | 607 | 93.67 | 100.00 |
| post_admission_min_score | 54.56 | 57.32 | 5 | 1369 | 89.28 | 100.00 |
| independent | 54.56 | 57.32 | 5 | 1369 | 89.28 | 100.00 |
| quota_preserving_competitive | 54.54 | 57.28 | 5 | 1369 | 89.24 | 100.00 |
| budget_uncontested_independent | 53.91 | 56.70 | 5 | 607 | 96.38 | 100.00 |
| conflict_removal_only | 52.53 | 55.44 | 5 | 528 | 95.32 | 100.00 |
| count_matched_score | 51.59 | 53.69 | 5 | 607 | 94.93 | 100.00 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | -0.22 | [-2.79, 2.36] | 3/5 | 1.0000 | +0.24 | +2.52;-2.63;-1.91;+0.72;+0.21 |
| pre_admission_competitive - budget_uncontested_independent | +1.01 | [-2.18, 4.20] | 2/5 | 0.8125 | +1.53 | -1.29;+3.13;+4.35;-1.11;-0.01 |
| pre_admission_competitive - budget_uniform_independent | -1.88 | [-7.08, 3.33] | 1/5 | 0.4375 | -0.99 | -0.89;-1.91;-8.63;-0.84;+2.88 |
| pre_admission_competitive - class_count_matched_independent | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - conflict_removal_only | +2.38 | [0.19, 4.58] | 5/5 | 0.0625 | +2.80 | +0.54;+5.11;+2.74;+1.15;+2.37 |
| pre_admission_competitive - count_matched_score | +3.33 | [-2.36, 9.02] | 4/5 | 0.1875 | +4.55 | +3.64;+4.60;-4.27;+4.54;+8.14 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | +0.35 | [-3.24, 3.95] | 3/5 | 0.8125 | +0.92 | +2.57;+1.47;-4.50;+2.26;-0.03 |
| pre_admission_competitive - post_admission_min_score | +0.35 | [-3.24, 3.95] | 3/5 | 0.8125 | +0.92 | +2.57;+1.47;-4.50;+2.26;-0.03 |
| pre_admission_competitive - quota_preserving_competitive | +0.38 | [-3.21, 3.97] | 4/5 | 0.6250 | +0.95 | +2.57;+1.47;-4.50;+2.26;+0.08 |
| pre_admission_competitive - seeds_only | -3.78 | [-11.46, 3.90] | 2/5 | 0.3125 | -3.63 | -5.08;+0.81;-13.88;-1.95;+1.20 |
| class_count_matched_independent - budget_proportional_independent | -0.22 | [-2.79, 2.36] | 3/5 | 1.0000 | +0.24 | +2.52;-2.63;-1.91;+0.72;+0.21 |
| class_count_matched_independent - budget_uniform_independent | -1.88 | [-7.08, 3.33] | 1/5 | 0.4375 | -0.99 | -0.89;-1.91;-8.63;-0.84;+2.88 |
| class_count_matched_independent - budget_uncontested_independent | +1.01 | [-2.18, 4.20] | 2/5 | 0.8125 | +1.53 | -1.29;+3.13;+4.35;-1.11;-0.01 |

### E2 / RF / original / Houston / rho 0.10

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| seeds_only | 58.70 | 61.86 | 5 | 0 |  |  |
| post_admission_min_score | 57.86 | 59.74 | 5 | 2729 | 82.62 | 100.00 |
| independent | 57.86 | 59.76 | 5 | 2729 | 82.61 | 100.00 |
| quota_preserving_competitive | 57.80 | 59.69 | 5 | 2731 | 82.56 | 100.00 |
| budget_uniform_independent | 56.36 | 58.82 | 5 | 1206 | 90.67 | 100.00 |
| budget_uncontested_independent | 55.82 | 58.28 | 5 | 1206 | 94.16 | 100.00 |
| count_matched_score | 54.76 | 56.85 | 5 | 1206 | 94.01 | 100.00 |
| budget_proportional_independent | 54.69 | 57.47 | 5 | 1206 | 90.27 | 100.00 |
| class_count_matched_independent | 54.09 | 57.31 | 5 | 1206 | 89.89 | 100.00 |
| fixed_ids_independent_labels | 54.09 | 57.31 | 5 | 1206 | 89.89 | 100.00 |
| pre_admission_competitive | 54.09 | 57.31 | 5 | 1206 | 89.89 | 100.00 |
| conflict_removal_only | 53.95 | 56.84 | 5 | 862 | 94.63 | 100.00 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | -0.61 | [-3.55, 2.34] | 3/5 | 0.8125 | -0.16 | +1.21;+0.48;-4.42;+1.09;-1.39 |
| pre_admission_competitive - budget_uncontested_independent | -1.73 | [-6.62, 3.16] | 1/5 | 0.4375 | -0.97 | -0.57;+3.83;-7.09;-2.13;-2.71 |
| pre_admission_competitive - budget_uniform_independent | -2.27 | [-6.52, 1.98] | 0/5 | 0.0625 | -1.51 | -0.19;-0.12;-7.97;-2.99;-0.08 |
| pre_admission_competitive - class_count_matched_independent | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - conflict_removal_only | +0.13 | [-2.15, 2.41] | 1/5 | 0.6250 | +0.47 | -0.52;+3.34;-0.10;-1.09;-0.98 |
| pre_admission_competitive - count_matched_score | -0.68 | [-8.62, 7.27] | 3/5 | 1.0000 | +0.47 | -2.79;+6.02;-10.50;+3.38;+0.50 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | -3.77 | [-11.23, 3.69] | 0/5 | 0.0625 | -2.45 | -0.38;-0.28;-14.43;-1.96;-1.81 |
| pre_admission_competitive - post_admission_min_score | -3.77 | [-11.22, 3.68] | 0/5 | 0.0625 | -2.43 | -0.38;-0.39;-14.43;-1.96;-1.71 |
| pre_admission_competitive - quota_preserving_competitive | -3.71 | [-11.22, 3.80] | 0/5 | 0.0625 | -2.37 | -0.38;-0.09;-14.43;-1.96;-1.70 |
| pre_admission_competitive - seeds_only | -4.62 | [-12.21, 2.98] | 2/5 | 0.3125 | -4.55 | -6.29;+0.48;-14.43;-2.87;+0.03 |
| class_count_matched_independent - budget_proportional_independent | -0.61 | [-3.55, 2.34] | 3/5 | 0.8125 | -0.16 | +1.21;+0.48;-4.42;+1.09;-1.39 |
| class_count_matched_independent - budget_uniform_independent | -2.27 | [-6.52, 1.98] | 0/5 | 0.0625 | -1.51 | -0.19;-0.12;-7.97;-2.99;-0.08 |
| class_count_matched_independent - budget_uncontested_independent | -1.73 | [-6.62, 3.16] | 1/5 | 0.4375 | -0.97 | -0.57;+3.83;-7.09;-2.13;-2.71 |

### E2 / RF / confirmation / MUUFL / rho 0.05

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| seeds_only | 51.79 | 60.47 | 5 | 0 |  |  |
| class_count_matched_independent | 51.77 | 55.13 | 5 | 2151 | 78.48 | 100.00 |
| fixed_ids_independent_labels | 51.77 | 55.13 | 5 | 2151 | 78.48 | 100.00 |
| pre_admission_competitive | 51.77 | 55.13 | 5 | 2151 | 78.48 | 100.00 |
| post_admission_min_score | 51.07 | 55.21 | 5 | 3963 | 72.63 | 100.00 |
| quota_preserving_competitive | 51.07 | 55.21 | 5 | 3963 | 72.63 | 100.00 |
| independent | 51.07 | 55.21 | 5 | 3963 | 72.63 | 100.00 |
| budget_uncontested_independent | 50.63 | 55.45 | 5 | 2151 | 80.12 | 100.00 |
| budget_proportional_independent | 50.18 | 54.34 | 5 | 2151 | 76.04 | 100.00 |
| count_matched_score | 48.68 | 54.72 | 5 | 2151 | 78.30 | 100.00 |
| budget_uniform_independent | 48.10 | 53.43 | 5 | 2151 | 72.95 | 100.00 |
| conflict_removal_only | 47.76 | 53.61 | 5 | 2147 | 75.22 | 100.00 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | +1.60 | [-2.10, 5.29] | 3/5 | 0.4375 | +0.78 | +5.25;-0.67;+4.07;+0.96;-1.63 |
| pre_admission_competitive - budget_uncontested_independent | +1.14 | [-4.33, 6.61] | 2/5 | 1.0000 | -0.32 | -1.34;-2.79;-0.87;+2.46;+8.23 |
| pre_admission_competitive - budget_uniform_independent | +3.67 | [-2.11, 9.46] | 4/5 | 0.1250 | +1.70 | +4.63;-2.05;+2.80;+10.77;+2.22 |
| pre_admission_competitive - class_count_matched_independent | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - conflict_removal_only | +4.02 | [-2.23, 10.27] | 4/5 | 0.1875 | +1.51 | +9.52;-2.72;+0.59;+7.61;+5.08 |
| pre_admission_competitive - count_matched_score | +3.09 | [1.44, 4.75] | 5/5 | 0.0625 | +0.41 | +3.58;+1.33;+2.33;+3.37;+4.85 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | +0.70 | [-1.92, 3.32] | 3/5 | 0.6250 | -0.08 | -1.15;-1.56;+2.33;+3.28;+0.61 |
| pre_admission_competitive - post_admission_min_score | +0.70 | [-1.92, 3.32] | 3/5 | 0.6250 | -0.08 | -1.15;-1.56;+2.33;+3.28;+0.61 |
| pre_admission_competitive - quota_preserving_competitive | +0.70 | [-1.92, 3.32] | 3/5 | 0.6250 | -0.08 | -1.15;-1.56;+2.33;+3.28;+0.61 |
| pre_admission_competitive - seeds_only | -0.01 | [-4.18, 4.15] | 3/5 | 1.0000 | -5.34 | +2.57;-2.60;-4.09;+0.18;+3.87 |
| class_count_matched_independent - budget_proportional_independent | +1.60 | [-2.10, 5.29] | 3/5 | 0.4375 | +0.78 | +5.25;-0.67;+4.07;+0.96;-1.63 |
| class_count_matched_independent - budget_uniform_independent | +3.67 | [-2.11, 9.46] | 4/5 | 0.1250 | +1.70 | +4.63;-2.05;+2.80;+10.77;+2.22 |
| class_count_matched_independent - budget_uncontested_independent | +1.14 | [-4.33, 6.61] | 2/5 | 1.0000 | -0.32 | -1.34;-2.79;-0.87;+2.46;+8.23 |

### E2 / RF / confirmation / MUUFL / rho 0.10

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| seeds_only | 51.79 | 60.47 | 5 | 0 |  |  |
| budget_uncontested_independent | 51.41 | 55.93 | 5 | 4295 | 78.97 | 100.00 |
| budget_proportional_independent | 50.73 | 54.98 | 5 | 4295 | 72.15 | 100.00 |
| count_matched_score | 50.13 | 56.40 | 5 | 4295 | 76.52 | 100.00 |
| pre_admission_competitive | 50.03 | 54.96 | 5 | 4295 | 75.94 | 100.00 |
| class_count_matched_independent | 50.03 | 54.96 | 5 | 4295 | 75.94 | 100.00 |
| fixed_ids_independent_labels | 50.03 | 54.96 | 5 | 4295 | 75.94 | 100.00 |
| quota_preserving_competitive | 48.69 | 57.98 | 5 | 7922 | 68.23 | 100.00 |
| post_admission_min_score | 48.64 | 57.92 | 5 | 7913 | 68.27 | 100.00 |
| independent | 48.62 | 57.89 | 5 | 7913 | 68.21 | 100.00 |
| conflict_removal_only | 48.52 | 54.43 | 5 | 3592 | 74.20 | 100.00 |
| budget_uniform_independent | 48.00 | 55.73 | 5 | 4295 | 67.86 | 100.00 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | -0.70 | [-7.60, 6.20] | 3/5 | 0.8125 | -0.02 | -10.25;+1.04;+3.56;+2.63;-0.46 |
| pre_admission_competitive - budget_uncontested_independent | -1.37 | [-8.92, 6.18] | 3/5 | 1.0000 | -0.97 | -11.03;-2.86;+0.82;+1.14;+5.06 |
| pre_admission_competitive - budget_uniform_independent | +2.04 | [-9.13, 13.20] | 4/5 | 0.6250 | -0.77 | -13.14;+7.46;+0.67;+7.84;+7.35 |
| pre_admission_competitive - class_count_matched_independent | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - conflict_removal_only | +1.51 | [-3.48, 6.51] | 4/5 | 0.3125 | +0.53 | +0.22;-4.13;+0.75;+6.04;+4.69 |
| pre_admission_competitive - count_matched_score | -0.09 | [-2.17, 1.98] | 2/5 | 0.8125 | -1.44 | +0.10;-0.59;-0.83;+2.64;-1.79 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | +1.42 | [-2.40, 5.23] | 3/5 | 0.4375 | -2.93 | -2.81;+2.73;-0.79;+3.67;+4.27 |
| pre_admission_competitive - post_admission_min_score | +1.40 | [-2.45, 5.25] | 3/5 | 0.4375 | -2.96 | -2.90;+2.73;-0.79;+3.67;+4.27 |
| pre_admission_competitive - quota_preserving_competitive | +1.34 | [-2.62, 5.31] | 3/5 | 0.4375 | -3.02 | -3.17;+2.73;-0.79;+3.67;+4.27 |
| pre_admission_competitive - seeds_only | -1.75 | [-6.06, 2.55] | 1/5 | 0.3125 | -5.51 | -6.89;-1.04;-2.79;-0.64;+2.59 |
| class_count_matched_independent - budget_proportional_independent | -0.70 | [-7.60, 6.20] | 3/5 | 0.8125 | -0.02 | -10.25;+1.04;+3.56;+2.63;-0.46 |
| class_count_matched_independent - budget_uniform_independent | +2.04 | [-9.13, 13.20] | 4/5 | 0.6250 | -0.77 | -13.14;+7.46;+0.67;+7.84;+7.35 |
| class_count_matched_independent - budget_uncontested_independent | -1.37 | [-8.92, 6.18] | 3/5 | 1.0000 | -0.97 | -11.03;-2.86;+0.82;+1.14;+5.06 |

### E2 / RF / raw_data / MUUFL / rho 0.05

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| seeds_only | 54.10 | 56.63 | 5 | 0 |  |  |
| budget_uniform_independent | 51.66 | 53.16 | 5 | 3034 | 77.92 | 76.15 |
| count_matched_score | 51.19 | 51.06 | 5 | 3034 | 81.65 | 83.18 |
| independent | 50.92 | 52.19 | 5 | 5657 | 76.47 | 75.15 |
| post_admission_min_score | 50.91 | 52.21 | 5 | 5657 | 76.50 | 75.15 |
| budget_proportional_independent | 50.90 | 52.75 | 5 | 3034 | 80.74 | 76.81 |
| quota_preserving_competitive | 50.84 | 52.10 | 5 | 5658 | 76.49 | 75.14 |
| fixed_ids_independent_labels | 50.47 | 50.62 | 5 | 3034 | 81.80 | 79.57 |
| pre_admission_competitive | 50.47 | 50.62 | 5 | 3034 | 81.80 | 79.57 |
| class_count_matched_independent | 50.41 | 50.65 | 5 | 3034 | 81.80 | 79.58 |
| conflict_removal_only | 50.17 | 51.40 | 5 | 2793 | 82.67 | 79.00 |
| budget_uncontested_independent | 47.98 | 49.71 | 5 | 3034 | 83.67 | 81.45 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | -0.43 | [-3.92, 3.06] | 2/5 | 0.8125 | -2.14 | +3.09;-0.25;-4.02;+1.29;-2.26 |
| pre_admission_competitive - budget_uncontested_independent | +2.49 | [-0.60, 5.59] | 4/5 | 0.1250 | +0.91 | -0.01;+3.46;+6.35;+1.09;+1.57 |
| pre_admission_competitive - budget_uniform_independent | -1.19 | [-8.29, 5.90] | 2/5 | 0.8125 | -2.54 | +8.04;-3.93;-6.09;+0.52;-4.51 |
| pre_admission_competitive - class_count_matched_independent | +0.07 | [-0.12, 0.25] | 1/5 | 1.0000 | -0.03 | +0.00;+0.33;+0.00;+0.00;+0.00 |
| pre_admission_competitive - conflict_removal_only | +0.30 | [-7.73, 8.33] | 4/5 | 0.6250 | -0.78 | +6.59;+0.58;-10.51;+3.42;+1.41 |
| pre_admission_competitive - count_matched_score | -0.72 | [-5.72, 4.28] | 3/5 | 0.8125 | -0.44 | +0.61;-0.17;-7.65;+2.78;+0.84 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | -0.45 | [-7.44, 6.55] | 2/5 | 1.0000 | -1.58 | +7.44;+2.23;-0.46;-6.71;-4.74 |
| pre_admission_competitive - post_admission_min_score | -0.44 | [-7.44, 6.56] | 2/5 | 1.0000 | -1.60 | +7.44;+2.25;-0.46;-6.71;-4.74 |
| pre_admission_competitive - quota_preserving_competitive | -0.37 | [-7.31, 6.57] | 2/5 | 1.0000 | -1.48 | +7.44;+2.39;-0.46;-6.49;-4.74 |
| pre_admission_competitive - seeds_only | -3.63 | [-6.81, -0.45] | 0/5 | 0.0625 | -6.01 | -1.96;-6.58;-0.89;-6.11;-2.60 |
| class_count_matched_independent - budget_proportional_independent | -0.50 | [-3.98, 2.99] | 2/5 | 0.8125 | -2.11 | +3.09;-0.58;-4.02;+1.29;-2.26 |
| class_count_matched_independent - budget_uniform_independent | -1.26 | [-8.41, 5.89] | 2/5 | 0.8125 | -2.51 | +8.04;-4.26;-6.09;+0.52;-4.51 |
| class_count_matched_independent - budget_uncontested_independent | +2.43 | [-0.64, 5.49] | 4/5 | 0.1250 | +0.94 | -0.01;+3.14;+6.35;+1.09;+1.57 |

### E2 / RF / raw_data / MUUFL / rho 0.10

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| seeds_only | 54.10 | 56.63 | 5 | 0 |  |  |
| class_count_matched_independent | 53.26 | 52.86 | 5 | 6064 | 78.74 | 77.91 |
| fixed_ids_independent_labels | 53.24 | 52.78 | 5 | 6064 | 78.74 | 77.91 |
| pre_admission_competitive | 53.24 | 52.78 | 5 | 6064 | 78.74 | 77.91 |
| post_admission_min_score | 51.67 | 54.16 | 5 | 11291 | 70.45 | 73.70 |
| independent | 51.65 | 54.17 | 5 | 11291 | 70.38 | 73.70 |
| quota_preserving_competitive | 51.63 | 54.14 | 5 | 11311 | 70.41 | 73.67 |
| count_matched_score | 51.31 | 52.50 | 5 | 6064 | 78.56 | 82.33 |
| budget_proportional_independent | 50.88 | 52.14 | 5 | 6064 | 75.90 | 74.99 |
| budget_uncontested_independent | 50.69 | 52.47 | 5 | 6064 | 80.72 | 80.44 |
| conflict_removal_only | 50.39 | 52.21 | 5 | 4789 | 79.40 | 78.22 |
| budget_uniform_independent | 50.08 | 53.57 | 5 | 6064 | 71.99 | 73.48 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | +2.36 | [-2.59, 7.30] | 3/5 | 0.6250 | +0.63 | +6.63;-0.92;+6.73;-0.94;+0.28 |
| pre_admission_competitive - budget_uncontested_independent | +2.55 | [-3.04, 8.14] | 3/5 | 0.4375 | +0.31 | -3.24;-0.26;+7.89;+2.48;+5.88 |
| pre_admission_competitive - budget_uniform_independent | +3.15 | [-2.26, 8.56] | 3/5 | 0.4375 | -0.79 | +8.02;-0.40;+0.35;+7.81;-0.02 |
| pre_admission_competitive - class_count_matched_independent | -0.02 | [-0.07, 0.02] | 0/5 | 0.5000 | -0.08 | +0.00;-0.05;+0.00;+0.00;-0.07 |
| pre_admission_competitive - conflict_removal_only | +2.85 | [-3.04, 8.74] | 3/5 | 0.3125 | +0.57 | +6.81;-1.27;-3.23;+6.70;+5.22 |
| pre_admission_competitive - count_matched_score | +1.92 | [-5.70, 9.55] | 3/5 | 0.6250 | +0.28 | -2.06;-5.22;+10.94;+2.62;+3.34 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | +1.58 | [-1.44, 4.61] | 4/5 | 0.1875 | -1.40 | +4.67;-1.64;+0.02;+2.41;+2.46 |
| pre_admission_competitive - post_admission_min_score | +1.57 | [-1.46, 4.61] | 4/5 | 0.1875 | -1.39 | +4.66;-1.75;+0.16;+2.36;+2.42 |
| pre_admission_competitive - quota_preserving_competitive | +1.60 | [-1.45, 4.66] | 3/5 | 0.3125 | -1.36 | +4.79;-1.52;-0.11;+2.36;+2.50 |
| pre_admission_competitive - seeds_only | -0.86 | [-8.17, 6.45] | 2/5 | 0.8125 | -3.85 | -3.44;-9.13;+6.35;-0.59;+2.52 |
| class_count_matched_independent - budget_proportional_independent | +2.38 | [-2.54, 7.30] | 3/5 | 0.6250 | +0.71 | +6.63;-0.87;+6.73;-0.94;+0.35 |
| class_count_matched_independent - budget_uniform_independent | +3.18 | [-2.20, 8.56] | 4/5 | 0.1875 | -0.71 | +8.02;-0.35;+0.35;+7.81;+0.05 |
| class_count_matched_independent - budget_uncontested_independent | +2.57 | [-3.02, 8.17] | 3/5 | 0.4375 | +0.39 | -3.24;-0.21;+7.89;+2.48;+5.95 |

### E2 / RF / raw_data / Trento / rho 0.05

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| seeds_only | 90.24 | 88.60 | 5 | 0 |  |  |
| count_matched_score | 86.47 | 84.23 | 5 | 4612 | 99.42 | 52.35 |
| budget_proportional_independent | 85.87 | 83.26 | 5 | 4612 | 99.34 | 52.43 |
| independent | 85.84 | 83.25 | 5 | 5377 | 99.33 | 51.95 |
| quota_preserving_competitive | 85.84 | 83.25 | 5 | 5377 | 99.33 | 51.95 |
| post_admission_min_score | 85.84 | 83.25 | 5 | 5377 | 99.33 | 51.95 |
| conflict_removal_only | 85.84 | 83.25 | 5 | 5377 | 99.33 | 51.95 |
| budget_uniform_independent | 85.80 | 83.09 | 5 | 4612 | 99.32 | 54.61 |
| fixed_ids_independent_labels | 85.71 | 82.97 | 5 | 4612 | 99.41 | 52.23 |
| class_count_matched_independent | 85.71 | 82.97 | 5 | 4612 | 99.41 | 52.23 |
| pre_admission_competitive | 85.71 | 82.97 | 5 | 4612 | 99.41 | 52.23 |
| budget_uncontested_independent | 85.56 | 82.57 | 5 | 4612 | 99.45 | 52.58 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | -0.16 | [-0.59, 0.27] | 2/5 | 0.6250 | -0.29 | -0.20;+0.14;-0.05;+0.06;-0.73 |
| pre_admission_competitive - budget_uncontested_independent | +0.16 | [-0.24, 0.56] | 3/5 | 0.3125 | +0.41 | +0.26;+0.23;-0.08;-0.23;+0.60 |
| pre_admission_competitive - budget_uniform_independent | -0.08 | [-0.27, 0.10] | 2/5 | 0.3125 | -0.12 | +0.03;+0.09;-0.28;-0.15;-0.12 |
| pre_admission_competitive - class_count_matched_independent | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - conflict_removal_only | -0.13 | [-0.49, 0.23] | 2/5 | 0.6250 | -0.27 | +0.15;+0.05;-0.26;-0.03;-0.57 |
| pre_admission_competitive - count_matched_score | -0.76 | [-2.23, 0.71] | 1/5 | 0.3125 | -1.26 | -0.64;+0.93;-1.73;-0.32;-2.04 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | -0.13 | [-0.49, 0.23] | 2/5 | 0.6250 | -0.27 | +0.15;+0.05;-0.26;-0.03;-0.57 |
| pre_admission_competitive - post_admission_min_score | -0.13 | [-0.49, 0.23] | 2/5 | 0.6250 | -0.27 | +0.15;+0.05;-0.26;-0.03;-0.57 |
| pre_admission_competitive - quota_preserving_competitive | -0.13 | [-0.49, 0.23] | 2/5 | 0.6250 | -0.27 | +0.15;+0.05;-0.26;-0.03;-0.57 |
| pre_admission_competitive - seeds_only | -4.53 | [-10.00, 0.95] | 0/5 | 0.0625 | -5.63 | -9.66;-0.22;-8.90;-1.59;-2.28 |
| class_count_matched_independent - budget_proportional_independent | -0.16 | [-0.59, 0.27] | 2/5 | 0.6250 | -0.29 | -0.20;+0.14;-0.05;+0.06;-0.73 |
| class_count_matched_independent - budget_uniform_independent | -0.08 | [-0.27, 0.10] | 2/5 | 0.3125 | -0.12 | +0.03;+0.09;-0.28;-0.15;-0.12 |
| class_count_matched_independent - budget_uncontested_independent | +0.16 | [-0.24, 0.56] | 3/5 | 0.3125 | +0.41 | +0.26;+0.23;-0.08;-0.23;+0.60 |

### E2 / RF / raw_data / Trento / rho 0.10

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| seeds_only | 90.24 | 88.60 | 5 | 0 |  |  |
| count_matched_score | 87.73 | 85.66 | 5 | 9222 | 99.13 | 50.13 |
| independent | 86.93 | 84.56 | 5 | 10751 | 99.06 | 48.30 |
| post_admission_min_score | 86.93 | 84.56 | 5 | 10751 | 99.06 | 48.30 |
| quota_preserving_competitive | 86.93 | 84.56 | 5 | 10751 | 99.06 | 48.30 |
| conflict_removal_only | 86.83 | 84.39 | 5 | 10748 | 99.06 | 48.29 |
| budget_uniform_independent | 86.52 | 84.04 | 5 | 9222 | 99.05 | 50.89 |
| budget_uncontested_independent | 86.47 | 83.44 | 5 | 9222 | 99.20 | 49.66 |
| fixed_ids_independent_labels | 86.38 | 83.58 | 5 | 9222 | 99.14 | 49.24 |
| class_count_matched_independent | 86.38 | 83.58 | 5 | 9222 | 99.14 | 49.24 |
| pre_admission_competitive | 86.38 | 83.58 | 5 | 9222 | 99.14 | 49.24 |
| budget_proportional_independent | 86.37 | 83.65 | 5 | 9222 | 99.10 | 49.19 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | +0.01 | [-0.60, 0.62] | 4/5 | 0.6250 | -0.07 | +0.46;+0.12;+0.19;+0.08;-0.83 |
| pre_admission_competitive - budget_uncontested_independent | -0.09 | [-0.36, 0.18] | 1/5 | 0.4375 | +0.14 | -0.44;-0.09;-0.03;-0.03;+0.14 |
| pre_admission_competitive - budget_uniform_independent | -0.14 | [-0.80, 0.53] | 3/5 | 0.8125 | -0.46 | -1.00;+0.25;+0.12;+0.26;-0.31 |
| pre_admission_competitive - class_count_matched_independent | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - conflict_removal_only | -0.45 | [-1.50, 0.61] | 2/5 | 0.3125 | -0.81 | -1.82;+0.25;-0.28;+0.23;-0.61 |
| pre_admission_competitive - count_matched_score | -1.35 | [-2.97, 0.27] | 1/5 | 0.1250 | -2.08 | -2.47;+0.50;-1.74;-0.54;-2.50 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | -0.55 | [-1.67, 0.57] | 2/5 | 0.3125 | -0.97 | -1.82;+0.25;-0.28;+0.23;-1.13 |
| pre_admission_competitive - post_admission_min_score | -0.55 | [-1.67, 0.57] | 2/5 | 0.3125 | -0.97 | -1.82;+0.25;-0.28;+0.23;-1.13 |
| pre_admission_competitive - quota_preserving_competitive | -0.55 | [-1.67, 0.57] | 2/5 | 0.3125 | -0.97 | -1.82;+0.25;-0.28;+0.23;-1.13 |
| pre_admission_competitive - seeds_only | -3.86 | [-7.69, -0.04] | 0/5 | 0.0625 | -5.02 | -8.51;-0.62;-5.18;-2.06;-2.94 |
| class_count_matched_independent - budget_proportional_independent | +0.01 | [-0.60, 0.62] | 4/5 | 0.6250 | -0.07 | +0.46;+0.12;+0.19;+0.08;-0.83 |
| class_count_matched_independent - budget_uniform_independent | -0.14 | [-0.80, 0.53] | 3/5 | 0.8125 | -0.46 | -1.00;+0.25;+0.12;+0.26;-0.31 |
| class_count_matched_independent - budget_uncontested_independent | -0.09 | [-0.36, 0.18] | 1/5 | 0.4375 | +0.14 | -0.44;-0.09;-0.03;-0.03;+0.14 |

### E2 / RF / raw_data / Houston / rho 0.05

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| seeds_only | 58.70 | 61.86 | 5 | 0 |  |  |
| count_matched_score | 56.17 | 58.92 | 5 | 32467 | 92.72 | 6.88 |
| post_admission_min_score | 54.64 | 59.30 | 5 | 79427 | 82.13 | 5.60 |
| quota_preserving_competitive | 54.55 | 59.23 | 5 | 79559 | 82.12 | 5.60 |
| independent | 54.50 | 59.19 | 5 | 79427 | 81.68 | 5.60 |
| class_count_matched_independent | 54.22 | 58.53 | 5 | 32467 | 91.96 | 8.21 |
| pre_admission_competitive | 54.19 | 58.49 | 5 | 32467 | 91.96 | 8.21 |
| fixed_ids_independent_labels | 54.19 | 58.49 | 5 | 32467 | 91.96 | 8.21 |
| budget_uncontested_independent | 54.01 | 57.64 | 5 | 32467 | 94.89 | 6.76 |
| budget_proportional_independent | 52.98 | 57.69 | 5 | 32467 | 90.85 | 9.18 |
| budget_uniform_independent | 52.74 | 57.93 | 5 | 32467 | 87.81 | 9.17 |
| conflict_removal_only | 52.67 | 55.91 | 5 | 19929 | 94.83 | 6.25 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | +1.21 | [-1.64, 4.06] | 4/5 | 0.3125 | +0.80 | -1.72;+0.31;+0.52;+4.16;+2.79 |
| pre_admission_competitive - budget_uncontested_independent | +0.18 | [-2.58, 2.94] | 3/5 | 1.0000 | +0.84 | -2.51;+3.49;+0.17;+0.70;-0.94 |
| pre_admission_competitive - budget_uniform_independent | +1.45 | [-1.98, 4.88] | 3/5 | 0.3125 | +0.55 | -0.80;+1.90;-1.79;+4.98;+2.97 |
| pre_admission_competitive - class_count_matched_independent | -0.03 | [-0.11, 0.05] | 0/5 | 1.0000 | -0.04 | +0.00;+0.00;+0.00;-0.14;+0.00 |
| pre_admission_competitive - conflict_removal_only | +1.53 | [-1.95, 5.00] | 3/5 | 0.3125 | +2.58 | -1.52;+5.43;+1.57;+2.86;-0.72 |
| pre_admission_competitive - count_matched_score | -1.98 | [-9.12, 5.17] | 2/5 | 0.8125 | -0.43 | -4.66;+0.71;-10.31;+4.81;-0.43 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | -0.30 | [-4.36, 3.75] | 3/5 | 1.0000 | -0.70 | -2.88;+0.74;-4.40;+3.58;+1.44 |
| pre_admission_competitive - post_admission_min_score | -0.45 | [-4.60, 3.70] | 3/5 | 0.8125 | -0.81 | -3.45;+0.72;-4.40;+3.44;+1.44 |
| pre_admission_competitive - quota_preserving_competitive | -0.36 | [-4.64, 3.92] | 3/5 | 1.0000 | -0.74 | -3.37;+0.77;-4.48;+3.69;+1.60 |
| pre_admission_competitive - seeds_only | -4.51 | [-11.34, 2.33] | 1/5 | 0.1875 | -3.38 | -7.94;+0.50;-12.42;-0.40;-2.27 |
| class_count_matched_independent - budget_proportional_independent | +1.24 | [-1.67, 4.15] | 4/5 | 0.3125 | +0.84 | -1.72;+0.31;+0.52;+4.30;+2.79 |
| class_count_matched_independent - budget_uniform_independent | +1.48 | [-2.00, 4.97] | 3/5 | 0.3125 | +0.59 | -0.80;+1.90;-1.79;+5.12;+2.97 |
| class_count_matched_independent - budget_uncontested_independent | +0.21 | [-2.56, 2.98] | 3/5 | 1.0000 | +0.88 | -2.51;+3.49;+0.17;+0.84;-0.94 |

### E2 / RF / raw_data / Houston / rho 0.10

| method | mean OA | mean AA | n splits | mean pool | pool purity | GT-labelled share |
|---|---|---|---|---|---|---|
| seeds_only | 58.70 | 61.86 | 5 | 0 |  |  |
| count_matched_score | 57.71 | 60.03 | 5 | 64926 | 89.14 | 5.30 |
| post_admission_min_score | 57.02 | 60.93 | 5 | 157997 | 75.94 | 3.97 |
| quota_preserving_competitive | 56.96 | 60.89 | 5 | 159110 | 75.77 | 3.95 |
| independent | 56.48 | 60.54 | 5 | 157997 | 74.94 | 3.97 |
| fixed_ids_independent_labels | 55.35 | 59.43 | 5 | 64926 | 86.93 | 5.73 |
| pre_admission_competitive | 55.35 | 59.43 | 5 | 64926 | 86.93 | 5.73 |
| class_count_matched_independent | 55.26 | 59.34 | 5 | 64926 | 86.94 | 5.73 |
| budget_proportional_independent | 54.45 | 59.21 | 5 | 64926 | 84.47 | 6.22 |
| budget_uncontested_independent | 53.57 | 57.34 | 5 | 64926 | 91.27 | 5.03 |
| budget_uniform_independent | 53.21 | 58.27 | 5 | 64926 | 80.43 | 6.27 |
| conflict_removal_only | 52.59 | 55.50 | 5 | 29742 | 92.93 | 4.93 |

| contrast | mean | 95% CI | wins/n | Wilcoxon p | AA mean | per split |
|---|---|---|---|---|---|---|
| pre_admission_competitive - budget_proportional_independent | +0.90 | [-3.45, 5.26] | 3/5 | 0.6250 | +0.22 | -4.49;+2.52;-0.41;+4.64;+2.26 |
| pre_admission_competitive - budget_uncontested_independent | +1.79 | [-1.50, 5.07] | 4/5 | 0.1875 | +2.09 | +0.53;+6.21;+2.04;+0.73;-0.59 |
| pre_admission_competitive - budget_uniform_independent | +2.14 | [-2.29, 6.58] | 4/5 | 0.3125 | +1.16 | +1.02;+5.12;-2.72;+6.17;+1.13 |
| pre_admission_competitive - class_count_matched_independent | +0.10 | [-0.18, 0.38] | 1/5 | 1.0000 | +0.09 | +0.00;+0.00;+0.50;-0.01;+0.00 |
| pre_admission_competitive - conflict_removal_only | +2.76 | [-2.05, 7.58] | 3/5 | 0.3125 | +3.93 | -0.24;+9.06;+2.53;+3.07;-0.60 |
| pre_admission_competitive - count_matched_score | -2.35 | [-9.38, 4.67] | 2/5 | 0.4375 | -0.60 | -7.35;+1.30;-8.69;+4.65;-1.66 |
| pre_admission_competitive - fixed_ids_independent_labels | +0.00 | [0.00, 0.00] | 0/5 |  | +0.00 | +0.00;+0.00;+0.00;+0.00;+0.00 |
| pre_admission_competitive - independent | -1.13 | [-6.90, 4.64] | 2/5 | 1.0000 | -1.11 | -2.51;+2.82;-8.47;+2.59;-0.09 |
| pre_admission_competitive - post_admission_min_score | -1.67 | [-7.64, 4.30] | 2/5 | 0.6250 | -1.51 | -4.91;+2.68;-8.35;+2.31;-0.08 |
| pre_admission_competitive - quota_preserving_competitive | -1.61 | [-7.55, 4.34] | 2/5 | 0.6250 | -1.46 | -4.66;+2.74;-8.37;+2.33;-0.07 |
| pre_admission_competitive - seeds_only | -3.35 | [-9.87, 3.18] | 2/5 | 0.3125 | -2.43 | -6.55;+2.37;-10.53;+0.55;-2.57 |
| class_count_matched_independent - budget_proportional_independent | +0.81 | [-3.62, 5.23] | 3/5 | 0.6250 | +0.14 | -4.49;+2.52;-0.91;+4.65;+2.26 |
| class_count_matched_independent - budget_uniform_independent | +2.05 | [-2.60, 6.70] | 4/5 | 0.3125 | +1.07 | +1.02;+5.12;-3.22;+6.18;+1.13 |
| class_count_matched_independent - budget_uncontested_independent | +1.69 | [-1.59, 4.97] | 4/5 | 0.1875 | +2.00 | +0.53;+6.21;+1.54;+0.74;-0.59 |

## Learner noise on identical pools

* E1 RF: OA range across learner seeds 0-2 on the same pool: median 0.51 pp, 95th percentile 1.85 pp, max 4.46 pp (1077 pools). RBF-SVM is deterministic (0 pp). Paper network: up to 8.28 pp.
* E2 RF: OA range across learner seeds 0-2 on the same pool: median 0.39 pp, 95th percentile 1.63 pp, max 4.46 pp (840 pools). RBF-SVM is deterministic (0 pp). Paper network: up to 8.28 pp.

## Run times

* E1 RF: 2442 distinct fits, fit 32.6 min + predict 4.3 min in total; median 0.61 s fit per model.
* E1 SVM: 814 distinct fits, fit 0.4 min + predict 3.0 min in total; median 0.01 s fit per model.
* E2 RF: 1599 distinct fits, fit 198.2 min + predict 2.8 min in total; median 0.81 s fit per model.
* 6828 result rows from 4855 distinct fits (identical pools reuse one fit).
* E2 selection (all rules + budget controls per cell): median 1.5 s, max 38.2 s.

## E2 claim statistics

| suite | dataset | split | rho | K | domain | claimed pixels | claim pairs | multi-claimed | |P| | infeasible controls |
|---|---|---|---|---|---|---|---|---|---|---|
| confirmation | MUUFL | 16180 | 0.050 | 11 | 42928 | 42848 | 76752 | 28437 | 2147 |  |
| confirmation | MUUFL | 16180 | 0.100 | 11 | 42928 | 42848 | 76752 | 28437 | 4289 |  |
| confirmation | MUUFL | 27182 | 0.050 | 11 | 42928 | 42891 | 78870 | 30567 | 2149 |  |
| confirmation | MUUFL | 27182 | 0.100 | 11 | 42928 | 42891 | 78870 | 30567 | 4293 |  |
| confirmation | MUUFL | 31415 | 0.050 | 11 | 42928 | 42927 | 77710 | 27845 | 2152 |  |
| confirmation | MUUFL | 31415 | 0.100 | 11 | 42928 | 42927 | 77710 | 27845 | 4297 |  |
| confirmation | MUUFL | 57721 | 0.050 | 11 | 42928 | 42928 | 78844 | 28564 | 2152 |  |
| confirmation | MUUFL | 57721 | 0.100 | 11 | 42928 | 42928 | 78844 | 28564 | 4297 |  |
| confirmation | MUUFL | 86753 | 0.050 | 11 | 42928 | 42925 | 83684 | 34809 | 2153 |  |
| confirmation | MUUFL | 86753 | 0.100 | 11 | 42928 | 42925 | 83684 | 34809 | 4298 |  |
| original | Houston | 123 | 0.050 | 15 | 11993 | 11993 | 27163 | 9749 | 606 |  |
| original | Houston | 123 | 0.100 | 15 | 11993 | 11993 | 27163 | 9749 | 1206 |  |
| original | Houston | 2021 | 0.050 | 15 | 11993 | 11992 | 28262 | 10544 | 608 |  |
| original | Houston | 2021 | 0.100 | 15 | 11993 | 11992 | 28262 | 10544 | 1207 |  |
| original | Houston | 3407 | 0.050 | 15 | 11993 | 11992 | 27040 | 10516 | 607 |  |
| original | Houston | 3407 | 0.100 | 15 | 11993 | 11992 | 27040 | 10516 | 1206 |  |
| original | Houston | 42 | 0.050 | 15 | 11993 | 11993 | 27434 | 10481 | 607 |  |
| original | Houston | 42 | 0.100 | 15 | 11993 | 11993 | 27434 | 10481 | 1207 |  |
| original | Houston | 9999 | 0.050 | 15 | 11993 | 11992 | 26341 | 10389 | 607 |  |
| original | Houston | 9999 | 0.100 | 15 | 11993 | 11992 | 26341 | 10389 | 1205 |  |
| original | MUUFL | 123 | 0.050 | 11 | 42928 | 42914 | 77633 | 27528 | 2150 |  |
| original | MUUFL | 123 | 0.100 | 11 | 42928 | 42914 | 77633 | 27528 | 4296 |  |
| original | MUUFL | 2021 | 0.050 | 11 | 42928 | 42539 | 80766 | 29860 | 2132 |  |
| original | MUUFL | 2021 | 0.100 | 11 | 42928 | 42539 | 80766 | 29860 | 4258 |  |
| original | MUUFL | 3407 | 0.050 | 11 | 42928 | 42925 | 74508 | 25920 | 2151 |  |
| original | MUUFL | 3407 | 0.100 | 11 | 42928 | 42925 | 74508 | 25920 | 4298 |  |
| original | MUUFL | 42 | 0.050 | 11 | 42928 | 42862 | 71079 | 23492 | 2149 |  |
| original | MUUFL | 42 | 0.100 | 11 | 42928 | 42862 | 71079 | 23492 | 4291 |  |
| original | MUUFL | 9999 | 0.050 | 11 | 42928 | 42834 | 83993 | 32428 | 2147 |  |
| original | MUUFL | 9999 | 0.100 | 11 | 42928 | 42834 | 83993 | 32428 | 4290 |  |
| original | Trento | 123 | 0.050 | 6 | 24140 | 24133 | 25494 | 1361 | 1209 |  |
| original | Trento | 123 | 0.100 | 6 | 24140 | 24133 | 25494 | 1361 | 2417 |  |
| original | Trento | 2021 | 0.050 | 6 | 24140 | 24064 | 27646 | 3582 | 1205 |  |
| original | Trento | 2021 | 0.100 | 6 | 24140 | 24064 | 27646 | 3582 | 2408 |  |
| original | Trento | 3407 | 0.050 | 6 | 24140 | 24109 | 26192 | 2083 | 1208 |  |
| original | Trento | 3407 | 0.100 | 6 | 24140 | 24109 | 26192 | 2083 | 2414 |  |
| original | Trento | 42 | 0.050 | 6 | 24140 | 24124 | 26599 | 2475 | 1209 |  |
| original | Trento | 42 | 0.100 | 6 | 24140 | 24124 | 26599 | 2475 | 2415 |  |
| original | Trento | 9999 | 0.050 | 6 | 24140 | 24122 | 27688 | 3566 | 1209 |  |
| original | Trento | 9999 | 0.100 | 6 | 24140 | 24122 | 27688 | 3566 | 2416 |  |
| raw_data | Houston | 123 | 0.050 | 15 | 649634 | 649557 | 1617802 | 578551 | 32484 |  |
| raw_data | Houston | 123 | 0.100 | 15 | 649634 | 649557 | 1617802 | 578551 | 64963 |  |
| raw_data | Houston | 2021 | 0.050 | 15 | 649634 | 649416 | 1614150 | 601383 | 32478 |  |
| raw_data | Houston | 2021 | 0.100 | 15 | 649634 | 649416 | 1614150 | 601383 | 64948 |  |
| raw_data | Houston | 3407 | 0.050 | 15 | 649634 | 648546 | 1591052 | 592595 | 32435 |  |
| raw_data | Houston | 3407 | 0.100 | 15 | 649634 | 648546 | 1591052 | 592595 | 64863 |  |
| raw_data | Houston | 42 | 0.050 | 15 | 649634 | 649508 | 1615331 | 599940 | 32483 |  |
| raw_data | Houston | 42 | 0.100 | 15 | 649634 | 649508 | 1615331 | 599940 | 64958 |  |
| raw_data | Houston | 9999 | 0.050 | 15 | 649634 | 648950 | 1516869 | 585670 | 32454 |  |
| raw_data | Houston | 9999 | 0.100 | 15 | 649634 | 648950 | 1516869 | 585670 | 64900 |  |
| raw_data | MUUFL | 123 | 0.050 | 11 | 60741 | 60700 | 113566 | 41419 | 3040 |  |
| raw_data | MUUFL | 123 | 0.100 | 11 | 60741 | 60700 | 113566 | 41419 | 6076 |  |
| raw_data | MUUFL | 2021 | 0.050 | 11 | 60741 | 60208 | 117750 | 43911 | 3017 |  |
| raw_data | MUUFL | 2021 | 0.100 | 11 | 60741 | 60208 | 117750 | 43911 | 6028 |  |
| raw_data | MUUFL | 3407 | 0.050 | 11 | 60741 | 60733 | 109032 | 38967 | 3042 |  |
| raw_data | MUUFL | 3407 | 0.100 | 11 | 60741 | 60733 | 109032 | 38967 | 6078 |  |
| raw_data | MUUFL | 42 | 0.050 | 11 | 60741 | 60633 | 104131 | 35870 | 3037 |  |
| raw_data | MUUFL | 42 | 0.100 | 11 | 60741 | 60633 | 104131 | 35870 | 6067 |  |
| raw_data | MUUFL | 9999 | 0.050 | 11 | 60741 | 60626 | 120776 | 46957 | 3036 |  |
| raw_data | MUUFL | 9999 | 0.100 | 11 | 60741 | 60626 | 120776 | 46957 | 6069 |  |
| raw_data | Trento | 123 | 0.050 | 6 | 93526 | 93105 | 103387 | 10282 | 4659 |  |
| raw_data | Trento | 123 | 0.100 | 6 | 93526 | 93105 | 103387 | 10282 | 9313 |  |
| raw_data | Trento | 2021 | 0.050 | 6 | 93526 | 91949 | 111061 | 19112 | 4600 |  |
| raw_data | Trento | 2021 | 0.100 | 6 | 93526 | 91949 | 111061 | 19112 | 9197 |  |
| raw_data | Trento | 3407 | 0.050 | 6 | 93526 | 92217 | 107538 | 15321 | 4613 |  |
| raw_data | Trento | 3407 | 0.100 | 6 | 93526 | 92217 | 107538 | 15321 | 9224 |  |
| raw_data | Trento | 42 | 0.050 | 6 | 93526 | 91504 | 107438 | 15934 | 4578 |  |
| raw_data | Trento | 42 | 0.100 | 6 | 93526 | 91504 | 107438 | 15934 | 9153 |  |
| raw_data | Trento | 9999 | 0.050 | 6 | 93526 | 92190 | 107995 | 15805 | 4612 |  |
| raw_data | Trento | 9999 | 0.100 | 6 | 93526 | 92190 | 107995 | 15805 | 9222 |  |

## Limitations

* The CPU learners (RandomForest, RBF-SVM on fixed hand-crafted features) are not the paper's 3-stage S2ENet; these results show whether the pool effect transfers to other learners, not what the paper's network does.
* E2 is one self-training round with an RF generator trained on the few seeds; it is not an iterative self-training method and its claim threshold 2/K was fixed in advance, not tuned.
* n = 5 splits per cell: t-intervals use df = 4 and the exact Wilcoxon cannot go below p = 0.0625. Many cells are tested without multiplicity correction, so isolated significant cells should not be over-read.
* Cells, learners, splits and settings are exactly those of the plan; any amendment is listed in the plan file.
* Pool purity uses ground truth for description only; raw-data pools contain pixels without ground truth, so their purity is over the GT-labelled share.
