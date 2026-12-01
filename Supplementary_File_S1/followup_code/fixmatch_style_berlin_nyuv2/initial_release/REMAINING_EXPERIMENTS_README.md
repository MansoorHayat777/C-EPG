# Two remaining generality experiments

This package sets up two **new exploratory** evaluations focused on reviewer requests:

1. **Different semi-supervised pseudo-labeling framework:** A FixMatch-style weak/strong consistency-training MLP applied to Berlin HSI-SAR. It does **not** use PGPL's original S²ENet architecture, warm-up/expansion/refinement implementation or spectral/elevation reliability gates. It is **not** an implementation of the original Google FixMatch algorithm. Each candidate's class-specific weak-teacher scores produce eligibility claims; five admission policies are applied before consistency training.
2. **RGB-D application outside remote sensing:** The same adapted framework applied to NYU Depth V2 labelled RGB-depth indoor images. It is a **pixel-feature** task with original semantic-label IDs selected by training-scene prevalence, not a standard NYU40 semantic-segmentation benchmark or image-level RGB-D classifier.

## Download and running

The official NYUv2 dataset page documents the labelled ~2.8 GB `.mat` release at https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html. To improve reliability the launcher downloads a mirrored copy from https://huggingface.co/andrew-healey/nyuv2 using huggingface_hub (data must be evaluated under the dataset's original conditions). The downloadable file is verified for HDF5 keys. It is stored in `data/_incoming/NYUv2_RGBD/nyu_depth_v2_labeled.mat`.

Prerequisites: the prior Berlin cross-modal experiment installation under the same PGPL project, Python 3.14 virtual environment and PyTorch with CUDA support (RTX 5090 recommended).

Extract this ZIP into `<WORKSPACE>\Downloads\PGPL-main\PGPL-main`, then run **once**:

```powershell
powershell -ExecutionPolicy Bypass -File .\RUN_REMAINING_EXPERIMENTS.ps1
```

The launcher tests a synthetic sample, validates the Berlin data, downloads and validates NYUv2, runs both experiments, and packages available results in `Downloads\Study2027_Remaining_Experiments_Results.zip`. Already completed `metrics.json` files are skipped on restart. A failure in a later stage still packages any earlier completed result files.

For Berlin only (no NYUv2 download), run `RUN_BERLIN_ONLY.ps1`.

## Exact experiment matrix

- Datasets: Berlin HSI-SAR; NYUv2 RGB-D.
- Methods: vanilla_fixmatch (confidence threshold), independent, post_admission, competitive, uncontested_first.
- 5 few-shot support splits: 42, 123, 2021, 3407, 9999.
- 3 model seeds: 2026, 1337, 3407.
- 5 labelled support samples per selected class.
- Warm-up 100 epochs (one checkpoint per split/model seed shared across methods), followed by 200 epochs of weak/strong consistency training; candidate ownership re-computed every 20 epochs.
- Total: **150 continuation training runs** and 30 shared warm-up checkpoints.
- Training continues long enough to generate learning-curve logs; no convergence or superiority claim is made before inspection.
- Candidate pools of up to 30,000 label-hidden points; up to 8,000 held-out evaluation points. No evaluation labels or evaluation features enter the training-side normalization.
- Berlin uses S2FL released TrainImage/TestImage. It is label-disjoint but same-scene and patches/features are not geographically independent.
- NYUv2 separates scene names into deterministic train/test groups. Native semantic classes are selected by frequency **using training-scene labels only**. This is not the official NYU40 or standard 795/654 benchmark protocol.
- Each split/model-seed starts from identical saved warm-up parameters. Method-specific updates result in policy-specific teacher distributions after epoch 0, as expected.
- All five policies share the same candidate data and per-class confidence-based eligibility formula; the vanilla high-confidence policy is deliberately not count-matched. The other methods use the same 10% ratio, but realized pool sizes can differ.

## Method description

The independent framework uses a compact neural feature-fusion MLP trained with supervised cross-entropy on 5-shot labels. During continuation it uses weak Gaussian perturbation to form pseudo-label confidence, stronger Gaussian perturbation plus feature masking to train a consistency objective, and a periodic re-selection step. Class-conditioned candidate claims are formed from per-class weak-view probabilities using a shared candidate-quantile gate, rather than the original PGPL HSI-LiDAR reliability scores. The selected class label is used for the strong-view consistency target if the weak teacher supports that class. Thus this tests **transfer of the conflict-aware admission principle into a FixMatch-style loop**, not the unchanged PGPL mechanism or original FixMatch benchmark.

## Auditing and statistics

Outputs under `study_2027/remaining_experiments/results/` include `protocol.json`, SHA-256 support/candidate/evaluation identities, per-policy selection hashes and class counts at each refresh, training-loss histories, per-class recalls, and OA/AA/kappa. `analysis.json` reports paired 95% Student-t intervals over 5 independent support splits after averaging 3 model seeds within each split. Model seeds are not counted as independent splits.

Do not pool percentages across datasets as if trials are exchangeable. Do not report accuracy improvement until actual training completes. Report NYUv2 as a nonstandard scene-grouped 8-class pixel-feature diagnostic, not official RGB-D semantic segmentation performance. For a stronger bqdW response, a conventional CNN on full RGB-depth images and an official benchmark would still be more persuasive; this study is a targeted initial transfer test.

## Data citations

- Silberman, Hoiem, Kohli, and Fergus (2012). Indoor Segmentation and Support Inference from RGBD Images. ECCV. Official data: https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html
- Sohn et al. (2020). FixMatch: Simplifying Semi-Supervised Learning with Consistency and Confidence. NeurIPS. https://papers.neurips.cc/paper/2020/hash/06964dce9addb1c5cb5d6e3d9838f733-Abstract.html
- S2FL Berlin HSI-SAR: https://github.com/danfenghong/ISPRS_S2FL
