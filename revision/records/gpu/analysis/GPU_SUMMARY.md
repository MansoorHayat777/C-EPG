# GPU runs G1/G2: analysis (100 validated runs)

All runs share one source revision (11 files hashed).

## Reproduction check (same command as the archived follow-up-runner runs)

OA of the new run minus the archived run with identical command, cache and seed. Training is not bit-wise deterministic (identical pools previously differed by up to 8.28 pp).

| Dataset | method | seed | n | mean diff (pp) | max abs diff | new mean OA | archived mean OA |
|---|---|---|---|---|---|---|---|
| MUUFL | independent | 2026 | 5 | -1.07 | 6.27 | 55.87 | 56.94 |
| MUUFL | pre_admission_competitive | 2026 | 5 | +0.16 | 1.49 | 61.54 | 61.38 |
| MUUFL | pre_admission_competitive | 1337 | 5 | -1.53 | 8.49 | 61.16 | 62.68 |
| MUUFL | pre_admission_competitive | 3407 | 5 | +2.82 | 6.25 | 64.41 | 61.59 |
| Trento | independent | 2026 | 5 | +0.65 | 6.98 | 92.89 | 92.24 |
| Trento | pre_admission_competitive | 2026 | 5 | +1.38 | 6.24 | 98.03 | 96.65 |

OA recomputed from full_inference_map.npy differs from summary.json by >0.05 pp in 0 run(s).

## G1: OA, competitive minus independent (seeds averaged within split)

| Dataset | seeds | indep OA | comp OA | diff [95% CI over splits] | splits won |
|---|---|---|---|---|---|
| MUUFL | 1337,2026,3407 | 57.27 | 62.37 | +5.10 [+2.39, +7.81] | 5/5 |
| Trento | 2026 | 92.89 | 98.03 | +5.14 [-4.30, +14.59] | 4/5 |

## G1: class distribution of the pool before (initial) and after (end of CPST) training

Means over splits (seeds averaged). share = class fraction of the pseudo-labelled pool; imbalance = max/min class count; H = normalised entropy of the class distribution.

| Dataset | method | stage | pseudo-labels | purity % | imbalance max/min | H | empty classes |
|---|---|---|---|---|---|---|---|
| MUUFL | independent | init | 3719 | 65.9 | 64.6 | 0.908 | 0.0 |
| MUUFL | independent | final | 6311 | 64.7 | 60.1 | 0.891 | 0.0 |
| MUUFL | pre_admission_competitive | init | 2484 | 73.0 | 58.9 | 0.862 | 0.0 |
| MUUFL | pre_admission_competitive | final | 5215 | 70.3 | 72.2 | 0.828 | 0.0 |
| Trento | independent | init | 969 | 96.1 | 229.7 | 0.735 | 0.0 |
| Trento | independent | final | 4554 | 95.0 | 22.0 | 0.872 | 0.0 |
| Trento | pre_admission_competitive | init | 933 | 98.6 | 230.3 | 0.706 | 0.0 |
| Trento | pre_admission_competitive | final | 4577 | 98.6 | 24.2 | 0.864 | 0.0 |

## G1: contested pixels (claimed by two or more classes) held by each class, before and after training

Means per run. init = contested pixels among the initial pseudo-labels; final = contested pixels in the pool at the end of CPST (initial ones after refinement plus those added by expansion); relabelled in/out = initial contested pixels moved into/out of the class by refinement.

| Dataset | class | init n (I / C) | init purity (I / C) | final n (I / C) | final purity (I / C) | added by expansion (I / C) | relabelled in/out (I) | relabelled in/out (C) |
|---|---|---|---|---|---|---|---|---|
| MUUFL | 1 Trees | 317 / 227 | 69.8 / 58.6 | 436 / 383 | 78.0 / 79.3 | 121 / 158 | 4 / 6 | 1 / 4 |
| MUUFL | 2 Mostly grass | 91 / 87 | 86.8 / 87.6 | 135 / 140 | 57.1 / 58.3 | 44 / 53 | 1 / 0 | 0 / 1 |
| MUUFL | 3 Mixed ground surface | 100 / 67 | 91.1 / 92.6 | 126 / 96 | 87.3 / 85.1 | 26 / 29 | 1 / 1 | 0 / 0 |
| MUUFL | 4 Dirt and sand | 260 / 163 | 77.2 / 82.6 | 288 / 198 | 77.5 / 83.2 | 28 / 36 | 1 / 1 | 0 / 1 |
| MUUFL | 5 Road | 102 / 67 | 48.4 / 46.2 | 140 / 111 | 28.4 / 28.7 | 38 / 45 | 0 / 0 | 0 / 0 |
| MUUFL | 6 Water | 460 / 132 | 66.3 / 100.0 | 481 / 148 | 63.7 / 99.6 | 18 / 16 | 5 / 2 | 0 / 0 |
| MUUFL | 7 Building shadow | 648 / 457 | 54.5 / 57.4 | 768 / 622 | 51.0 / 51.4 | 121 / 163 | 4 / 5 | 3 / 1 |
| MUUFL | 8 Building | 140 / 44 | 54.9 / 60.0 | 171 / 74 | 67.0 / 75.3 | 31 / 29 | 1 / 0 | 0 / 0 |
| MUUFL | 9 Sidewalk | 193 / 91 | 28.3 / 31.3 | 228 / 132 | 28.1 / 27.7 | 36 / 40 | 1 / 1 | 1 / 0 |
| MUUFL | 10 Yellow curb | 89 / 20 | 30.8 / 36.8 | 101 / 30 | 22.8 / 23.2 | 12 / 10 | 1 / 1 | 0 / 0 |
| MUUFL | 11 Cloth panels | 37 / 5 | 16.2 / 50.0 | 41 / 8 | 15.6 / 50.0 | 4 / 2 | 0 / 0 | 0 / 0 |

MUUFL independent: contested pixels in the pool per run, init 2437, final 2916.

MUUFL pre_admission_competitive: contested pixels in the pool per run, init 1360, final 1943.
| Trento | 1 Apple trees | 33 / 5 | 3.1 / 4.2 | 49 / 7 | 2.7 / 15.0 | 12 / 2 | 4 / 0 | 0 / 0 |
| Trento | 2 Buildings | 4 / 4 | 88.3 / 87.5 | 7 / 8 | 90.8 / 75.7 | 2 / 4 | 0 / 0 | 0 / 0 |
| Trento | 3 Ground | 0 / 0 | nan / nan | 0 / 0 | nan / nan | 0 / 0 | 0 / 0 | 0 / 0 |
| Trento | 4 Wood | 0 / 0 | nan / nan | 0 / 0 | nan / nan | 0 / 0 | 0 / 0 | 0 / 0 |
| Trento | 5 Vineyard | 57 / 56 | 100.0 / 100.0 | 69 / 89 | 100.0 / 100.0 | 16 / 33 | 0 / 4 | 0 / 0 |
| Trento | 6 Roads | 0 / 0 | 50.0 / 50.0 | 2 / 1 | 62.5 / 66.7 | 1 / 0 | 0 / 0 | 0 / 0 |

Trento independent: contested pixels in the pool per run, init 94, final 126.

Trento pre_admission_competitive: contested pixels in the pool per run, init 65, final 104.

## G1: per class, initial and final pseudo-labels, purity, and test-accuracy change

Counts are means per run; dAcc = competitive minus independent test accuracy (pp), seeds averaged within split, 95% t-CI over splits.

| Dataset | class | init n (I / C) | init purity (I / C) | final n (I / C) | final purity (I / C) | added by expansion (I / C) | expansion purity (I / C) | dAcc |
|---|---|---|---|---|---|---|---|---|
| MUUFL | 1 Trees | 637 / 493 | 76.3 / 75.6 | 1399 / 1395 | 81.6 / 84.6 | 765 / 905 | 90.9 / 91.8 | +7.25 [+2.20, +12.30] |
| MUUFL | 2 Mostly grass | 429 / 411 | 75.4 / 76.0 | 966 / 925 | 62.4 / 65.1 | 538 / 516 | 52.1 / 56.5 | +4.16 [-2.90, +11.23] |
| MUUFL | 3 Mixed ground surface | 186 / 145 | 91.7 / 92.7 | 382 / 342 | 88.1 / 90.5 | 196 / 197 | 85.5 / 89.0 | +1.89 [-2.85, +6.63] |
| MUUFL | 4 Dirt and sand | 273 / 169 | 77.6 / 82.8 | 325 / 233 | 76.6 / 80.9 | 52 / 64 | 66.5 / 73.7 | +4.44 [-11.68, +20.56] |
| MUUFL | 5 Road | 365 / 317 | 73.8 / 73.0 | 796 / 793 | 72.5 / 69.9 | 430 / 477 | 72.0 / 68.1 | +2.48 [-2.90, +7.85] |
| MUUFL | 6 Water ** | 460 / 132 | 66.3 / 100.0 | 517 / 150 | 59.4 / 99.5 | 54 / 18 | 6.6 / 94.0 | -4.01 [-7.51, -0.52] |
| MUUFL | 7 Building shadow | 708 / 507 | 54.6 / 57.3 | 889 / 744 | 48.7 / 48.2 | 181 / 235 | 25.4 / 27.5 | +11.44 [-7.60, +30.48] |
| MUUFL | 8 Building | 237 / 125 | 72.2 / 82.1 | 390 / 290 | 72.7 / 82.9 | 153 / 164 | 74.0 / 83.0 | +5.45 [-0.02, +10.93] |
| MUUFL | 9 Sidewalk ** | 243 / 121 | 37.3 / 40.3 | 338 / 196 | 32.3 / 33.5 | 95 / 73 | 22.1 / 26.1 | -4.43 [-16.42, +7.56] |
| MUUFL | 10 Yellow curb | 108 / 33 | 36.5 / 55.8 | 170 / 76 | 20.0 / 31.4 | 61 / 42 | 5.4 / 13.3 | -0.72 [-10.77, +9.33] |
| MUUFL | 11 Cloth panels | 73 / 32 | 77.6 / 96.5 | 140 / 72 | 64.4 / 79.4 | 67 / 40 | 52.6 / 62.7 | -5.31 [-29.38, +18.76] |
| Trento | 1 Apple trees ** | 35 / 6 | 27.0 / 29.2 | 699 / 555 | 80.8 / 95.5 | 656 / 548 | 83.7 / 96.4 | +0.69 [-0.65, +2.04] |
| Trento | 2 Buildings | 192 / 190 | 96.9 / 96.8 | 551 / 552 | 95.8 / 95.3 | 358 / 362 | 95.3 / 94.5 | +0.31 [-3.71, +4.33] |
| Trento | 3 Ground | 6 / 6 | 100.0 / 100.0 | 69 / 68 | 96.1 / 95.3 | 63 / 63 | 96.0 / 94.9 | -0.42 [-1.13, +0.29] |
| Trento | 4 Wood | 88 / 88 | 100.0 / 100.0 | 1278 / 1269 | 100.0 / 100.0 | 1190 / 1181 | 100.0 / 100.0 | +0.05 [-0.14, +0.25] |
| Trento | 5 Vineyard ** | 442 / 438 | 99.9 / 99.9 | 1397 / 1591 | 99.7 / 99.9 | 963 / 1153 | 99.6 / 99.9 | +14.39 [-11.74, +40.52] |
| Trento | 6 Roads | 206 / 204 | 99.5 / 99.5 | 560 / 542 | 99.6 / 99.5 | 354 / 337 | 99.6 / 99.5 | +0.09 [-1.40, +1.59] |

MUUFL: across classes, Spearman(log final-count ratio C/I, dAcc) = +0.64 (p=0.04); Spearman(final purity change, dAcc) = -0.36 (p=0.27); n=11 classes.

Trento: across classes, Spearman(log final-count ratio C/I, dAcc) = +0.26 (p=0.62); Spearman(final purity change, dAcc) = +0.71 (p=0.11); n=6 classes.

## G1: focus classes over CPST rounds (mean count / purity of pseudo-labels per run)


**MUUFL: Water**

| snapshot | event | round | independent n | independent purity | competitive n | competitive purity |
|---|---|---|---|---|---|---|
| 0 | init | 0 | 460 | 66.3 | 132 | 100.0 |
| 1 | cou | 1 | 462 | 66.0 | 133 | 100.0 |
| 3 | cou | 2 | 466 | 65.5 | 134 | 100.0 |
| 5 | cou | 3 | 470 | 64.9 | 135 | 100.0 |
| 7 | cou | 4 | 473 | 64.5 | 137 | 100.0 |
| 9 | cou | 5 | 477 | 63.9 | 139 | 99.9 |
| 11 | cou | 6 | 481 | 63.4 | 140 | 99.9 |
| 13 | cou | 7 | 486 | 62.8 | 141 | 99.8 |
| 15 | cou | 8 | 491 | 62.2 | 143 | 99.8 |
| 17 | cou | 9 | 496 | 61.7 | 144 | 99.7 |
| 19 | cou | 10 | 501 | 61.0 | 146 | 99.6 |
| 21 | cou | 11 | 507 | 60.5 | 147 | 99.6 |
| 23 | cou | 12 | 512 | 59.9 | 148 | 99.5 |
| 25 | cou | 13 | 517 | 59.4 | 150 | 99.5 |
| 27 | final | 13 | 517 | 59.4 | 150 | 99.5 |

**MUUFL: Sidewalk**

| snapshot | event | round | independent n | independent purity | competitive n | competitive purity |
|---|---|---|---|---|---|---|
| 0 | init | 0 | 243 | 37.3 | 121 | 40.3 |
| 1 | cou | 1 | 247 | 37.0 | 125 | 39.6 |
| 3 | cou | 2 | 252 | 36.7 | 128 | 39.3 |
| 5 | cou | 3 | 257 | 36.3 | 132 | 38.5 |
| 7 | cou | 4 | 262 | 35.9 | 136 | 38.0 |
| 9 | cou | 5 | 268 | 35.6 | 143 | 37.4 |
| 11 | cou | 6 | 275 | 35.3 | 149 | 36.9 |
| 13 | cou | 7 | 283 | 34.7 | 154 | 36.3 |
| 15 | cou | 8 | 291 | 34.3 | 159 | 35.9 |
| 17 | cou | 9 | 300 | 33.8 | 166 | 35.3 |
| 19 | cou | 10 | 311 | 33.3 | 173 | 34.8 |
| 21 | cou | 11 | 320 | 32.9 | 181 | 34.3 |
| 23 | cou | 12 | 328 | 32.6 | 189 | 33.8 |
| 25 | cou | 13 | 338 | 32.3 | 196 | 33.5 |
| 27 | final | 13 | 338 | 32.3 | 196 | 33.5 |

**Trento: Apple trees**

| snapshot | event | round | independent n | independent purity | competitive n | competitive purity |
|---|---|---|---|---|---|---|
| 0 | init | 0 | 35 | 27.0 | 6 | 29.2 |
| 1 | cou | 1 | 79 | 67.9 | 35 | 83.5 |
| 3 | cou | 2 | 120 | 73.9 | 77 | 90.9 |
| 5 | cou | 3 | 172 | 76.1 | 121 | 93.4 |
| 7 | cou | 4 | 225 | 77.9 | 159 | 94.4 |
| 9 | cou | 5 | 272 | 78.8 | 204 | 94.8 |
| 11 | cou | 6 | 322 | 79.8 | 247 | 95.4 |
| 13 | cou | 7 | 375 | 80.2 | 288 | 95.5 |
| 15 | cou | 8 | 432 | 80.2 | 340 | 95.4 |
| 17 | cou | 9 | 487 | 80.6 | 385 | 95.6 |
| 19 | cou | 10 | 539 | 80.5 | 425 | 95.8 |
| 21 | cou | 11 | 590 | 80.5 | 470 | 95.8 |
| 23 | cou | 12 | 644 | 80.5 | 509 | 95.6 |
| 25 | cou | 13 | 699 | 80.8 | 555 | 95.5 |
| 27 | final | 13 | 699 | 80.8 | 555 | 95.5 |

**Trento: Vineyard**

| snapshot | event | round | independent n | independent purity | competitive n | competitive purity |
|---|---|---|---|---|---|---|
| 0 | init | 0 | 442 | 99.9 | 438 | 99.9 |
| 1 | cou | 1 | 499 | 99.8 | 521 | 99.8 |
| 3 | cou | 2 | 563 | 99.8 | 608 | 99.8 |
| 5 | cou | 3 | 628 | 99.8 | 675 | 99.8 |
| 7 | cou | 4 | 690 | 99.7 | 763 | 99.8 |
| 9 | cou | 5 | 766 | 99.8 | 850 | 99.8 |
| 11 | cou | 6 | 835 | 99.7 | 940 | 99.8 |
| 13 | cou | 7 | 914 | 99.7 | 1035 | 99.8 |
| 15 | cou | 8 | 994 | 99.7 | 1124 | 99.8 |
| 17 | cou | 9 | 1072 | 99.7 | 1219 | 99.8 |
| 19 | cou | 10 | 1154 | 99.8 | 1310 | 99.9 |
| 21 | cou | 11 | 1236 | 99.8 | 1407 | 99.9 |
| 23 | cou | 12 | 1317 | 99.7 | 1499 | 99.9 |
| 25 | cou | 13 | 1397 | 99.7 | 1591 | 99.9 |
| 27 | final | 13 | 1397 | 99.7 | 1591 | 99.9 |

## G2: lambda sensitivity (full PGPL, rho=10%, seed 2026; lambda=0.04 from G1)

| Dataset | lambda | init purity I / C | OA indep | OA comp | comp - indep [95% CI] | splits won |
|---|---|---|---|---|---|---|
| MUUFL | 0.01 | 66.3 / 72.9 | 56.07 | 57.68 | +1.61 [-3.68, +6.90] | 4/5 |
| MUUFL | 0.04 | 65.9 / 73.0 | 55.87 | 61.54 | +5.67 [-0.25, +11.60] | 5/5 |
| MUUFL | 0.25 | 62.9 / 71.5 | 57.26 | 60.34 | +3.08 [-1.47, +7.63] | 4/5 |
| MUUFL | 1 | 62.2 / 70.9 | 58.34 | 62.02 | +3.68 [-7.80, +15.16] | 4/5 |
| Trento | 0.01 | 96.0 / 98.5 | 91.99 | 98.29 | +6.31 [-6.14, +18.75] | 4/5 |
| Trento | 0.04 | 96.1 / 98.6 | 92.89 | 98.03 | +5.14 [-4.30, +14.59] | 4/5 |
| Trento | 0.25 | 96.4 / 98.8 | 92.07 | 95.98 | +3.90 [-0.27, +8.08] | 5/5 |
| Trento | 1 | 96.4 / 98.5 | 92.56 | 95.45 | +2.89 [+0.31, +5.46] | 4/5 |

Range of the split-mean OA over the lambda grid (max - min):

- MUUFL independent: 2.47 pp over 4 lambda values
- MUUFL pre_admission_competitive: 4.34 pp over 4 lambda values
- MUUFL diff: 4.07 pp over 4 lambda values
- Trento independent: 0.90 pp over 4 lambda values
- Trento pre_admission_competitive: 2.84 pp over 4 lambda values
- Trento diff: 3.42 pp over 4 lambda values
- MUUFL independent: mean within-split SD of OA across lambda 3.78 pp
- MUUFL pre_admission_competitive: mean within-split SD of OA across lambda 3.50 pp
- Trento independent: mean within-split SD of OA across lambda 1.08 pp
- Trento pre_admission_competitive: mean within-split SD of OA across lambda 1.83 pp
