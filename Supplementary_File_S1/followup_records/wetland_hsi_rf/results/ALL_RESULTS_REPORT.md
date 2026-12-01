# Wetland V3 combined audit

All results are exploratory HSI-only Random Forest results, not the original HSI-LiDAR PGPL model.

The proposed-derived class-count controls are **diagnostic**. They are not deployable baselines and cannot establish a uniquely beneficial assignment operator.

| Run | Comparator | Proposed minus comparator OA (pp) | Positive splits | 95% CI |
|---|---|---:|---:|---|
| ZY_YC_119_pixel | support_only | +2.044 | 4/5 | [-1.566, 5.6537] |
| ZY_YC_119_pixel | independent | +5.072 | 5/5 | [-0.6464, 10.7898] |
| ZY_YC_119_pixel | post_admission_min_score | +4.655 | 5/5 | [-1.0342, 10.3434] |
| ZY_YC_119_pixel | greedy_class_matched | +0.024 | 1/5 | [-0.042, 0.0892] |
| ZY_YC_119_pixel | uncontested_first_matched | +1.935 | 5/5 | [0.888, 2.9814] |
| ZY_YC_119_pixel | random_class_matched | +8.461 | 5/5 | [6.3716, 10.5509] |
| ZY_YC_119_pixel | owner_random_rank_matched | +3.600 | 5/5 | [2.8518, 4.3476] |
| ZY_YC_119_spatial_tiles | support_only | -0.012 | 2/5 | [-5.4265, 5.4025] |
| ZY_YC_119_spatial_tiles | independent | +4.737 | 4/5 | [-1.9023, 11.3769] |
| ZY_YC_119_spatial_tiles | post_admission_min_score | +4.990 | 3/5 | [-1.7209, 11.7008] |
| ZY_YC_119_spatial_tiles | greedy_class_matched | +0.000 | 0/5 | [0.0, 0.0] |
| ZY_YC_119_spatial_tiles | uncontested_first_matched | +3.859 | 5/5 | [0.3572, 7.3604] |
| ZY_YC_119_spatial_tiles | random_class_matched | +16.590 | 5/5 | [8.6574, 24.5235] |
| ZY_YC_119_spatial_tiles | owner_random_rank_matched | +12.664 | 5/5 | [3.9969, 21.3301] |
| ZY_YC_147_pixel | support_only | +0.084 | 3/5 | [-1.1022, 1.27] |
| ZY_YC_147_pixel | independent | +2.924 | 5/5 | [-1.8996, 7.7468] |
| ZY_YC_147_pixel | post_admission_min_score | +2.696 | 4/5 | [-2.3268, 7.7178] |
| ZY_YC_147_pixel | greedy_class_matched | -0.078 | 0/5 | [-0.2953, 0.1389] |
| ZY_YC_147_pixel | uncontested_first_matched | +1.114 | 4/5 | [-0.322, 2.5508] |
| ZY_YC_147_pixel | random_class_matched | +6.209 | 5/5 | [2.186, 10.2317] |
| ZY_YC_147_pixel | owner_random_rank_matched | +2.648 | 4/5 | [0.1626, 5.1339] |
| ZY_YC_147_spatial_tiles | support_only | -0.485 | 1/5 | [-2.6898, 1.7191] |
| ZY_YC_147_spatial_tiles | independent | +2.912 | 4/5 | [-1.4015, 7.2258] |
| ZY_YC_147_spatial_tiles | post_admission_min_score | +2.014 | 2/5 | [-2.2191, 6.2463] |
| ZY_YC_147_spatial_tiles | greedy_class_matched | +0.000 | 0/5 | [0.0, 0.0] |
| ZY_YC_147_spatial_tiles | uncontested_first_matched | +2.367 | 3/5 | [-4.3408, 9.0741] |
| ZY_YC_147_spatial_tiles | random_class_matched | +17.970 | 5/5 | [8.4757, 27.4649] |
| ZY_YC_147_spatial_tiles | owner_random_rank_matched | +11.095 | 4/5 | [0.2176, 21.9725] |

## Data-integrity and pool-identity audit

### ZY_YC_119_pixel
- Evaluation and candidates disjoint: True
- Evaluation and support disjoint: True
- Matched controls exactly reproducing the proposed pool across splits: {'greedy_class_matched': 4, 'uncontested_first_matched': 0, 'random_class_matched': 0, 'owner_random_rank_matched': 0}
- Infeasible controls: {}

### ZY_YC_119_spatial_tiles
- Evaluation and candidates disjoint: True
- Evaluation and support disjoint: True
- Matched controls exactly reproducing the proposed pool across splits: {'greedy_class_matched': 5, 'uncontested_first_matched': 0, 'random_class_matched': 0, 'owner_random_rank_matched': 0}
- Infeasible controls: {}

### ZY_YC_147_pixel
- Evaluation and candidates disjoint: True
- Evaluation and support disjoint: True
- Matched controls exactly reproducing the proposed pool across splits: {'greedy_class_matched': 4, 'uncontested_first_matched': 0, 'random_class_matched': 0, 'owner_random_rank_matched': 0}
- Infeasible controls: {}

### ZY_YC_147_spatial_tiles
- Evaluation and candidates disjoint: True
- Evaluation and support disjoint: True
- Matched controls exactly reproducing the proposed pool across splits: {'greedy_class_matched': 5, 'uncontested_first_matched': 0, 'random_class_matched': 0, 'owner_random_rank_matched': 0}
- Infeasible controls: {}

## Scientific interpretation

Compare paired downstream OA and AA, not just pseudo-label purity. Check whether any count-matched control actually differs from the proposed selected pixel-label pairs.
Pixel-holdout and spatial-tile-holdout findings are separate protocols and must not be pooled as independent replications.
Both same-scene protocols can still share acquisition-specific characteristics. Neither establishes cross-location generalization.
All candidate scores use training support labels and raw HSI features only. Ground-truth labels are used to define held-out evaluation regions and, retrospectively, to audit known candidate labels.
The spatial-tile protocol holds out whole tiles with a buffer; this is not the original released cross-scene protocol.
Avoid claiming that the best-performing control proves causality unless the matched pool identities support the mechanism.
