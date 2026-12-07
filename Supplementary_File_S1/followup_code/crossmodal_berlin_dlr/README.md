# Cross-modality experiments, version 1

This is a **controlled two-stream point-feature neural adaptation**, not the released PGPL S2ENet backbone. It preserves the **100 warmup, 200 confidence-guided expansion and refinement, 10 fine-tuning epochs** but uses its own smaller two-stream model; it approximates the original PGPL confidence-guided expansion stage with a new point-feature network. Report these experiments as *modality-adapted neural diagnostics*, **not full unchanged PGPL**, and do not directly pool their results with original PGPL numerical comparisons.

## Datasets
- BerlinHSISAR: S2FL 244-band HSI and four-channel SAR with official non-overlapping label masks. All official test-labelled pixels are excluded from pseudo-label candidates. Evaluation is sampled from official test labels using a fixed seed, and shared across methods and splits.
- DLRBerlin/DLRMunich: DLR MSLCC four-channel Sentinel-2 and single-channel Sentinel-1. Leftmost 60% columns used for support/candidates; rightmost 30% for evaluation, with 10% width spatial gap. Uses labels >0 and <255. All candidate samples are drawn without looking at their labels.
- Support labels: five per class, five split seeds. Three independent model seeds per split. Different support splits on the same underlying map are correlated; only 5 splits are sampling units, not 15 independent examples.
- Different labels and sensors are never conflated. Berlin SAR uses log1p; Sentinel-1 uses log1p. All vector normalization uses non-evaluation candidate+support data.

## Selectors
Four methods: independent (ascending last-writer), post_admission minimum-score dedup, competitive pre-admission minimum-score assignment, and simple uncontested-first conflict-aware admission. Selection uses label-blind support-prototype spectral-angle and Euclidean SAR reliability, with per-class quantile gates calculated from unlabelled candidates. No hidden candidate ground truth is used. Comparators use different natural per-class budgets, so results alone do not prove uniqueness of the owner function.

## Training
Two-stream neural MLP over aligned centre-pixel channels, AdamW, 100+200+10 epochs with confidence-guided expansion and refinement every 15 epochs. It does not include original spatial patch convolutions. Memory-safe for DLR by taking bounded candidate/evaluation samples. Long training is intentional and can be resumed: completed metrics are skipped.

## Run
Unzip at project root. From active virtual environment:

```powershell
powershell -ExecutionPolicy Bypass -File .\RUN_CROSS_MODAL.ps1
```

Output `study_2027/cross_modal/results/` and `Downloads/CrossModal_Results.zip`. For a single city, call e.g.:

```powershell
python .\cross_modal\run.py --project . --dataset BerlinHSISAR
```

Requirements: numpy scipy tifffile torch. DLR TIFF loading requires memory mapping support (uncompressed regular TIFF). Large Berlin MATLAB data are converted to float32 NPY once. Keep at least 4 GB free disk plus RAM for the one-time conversion.

## Validity limitations
- This is a preliminary study, not a faithful full-PGPL replication; avoid "full PGPL" in follow-up until a true source-level backbone integration exists.
- Berlin has label-disjoint train/test, but neighbouring patches could overlap if added later. Current point-features avoid patch receptive fields.
- DLR train/test use spatial columns, but random support sampling occurs within a single scene. No cross-city domain shift claim can be drawn from two same-city experiments.
- Official DLR annotation coding must be confirmed from README: 0 and 255 are assumed ignore.
- Candidate gates are quantile-calibrated separately for each support split without evaluation labels, a deliberate hyperparameter adaptation. They are held fixed across selection methods.
- The training implementation approximates PGPL-style confidence-guided expansion but is not identical to the released PGPL implementation.

## Experiment size and audit
Default: 3 datasets × 5 support splits × 3 neural seeds × 4 selectors = **180 neural training runs**, each with 310 epochs. Run one dataset separately if compute is constrained. Results are not generated in the package and must be produced on the local machine. `summarize.py` computes means and **split-level** paired 95% t intervals, averaging model seeds within support splits.

The original S2FL Berlin training map contains 2,820 labelled pixels and the official test map has 461,851; the maps have zero labelled overlap. All Berlin test pixels are excluded from candidate scores and from calibration. DLR city holdouts are set by columns, not an official predefined split.


### V1.1 loader repair (2026-11-10)

This version fixes validation failing at `tifffile.memmap` on DLR annotation GeoTIFFs.
Compressed/non-mappable TIFFs are decoded once into disk-backed `.npy` caches at
`study_2027/cross_modal/cache/dlr_tiff/`, while uncompressed TIFFs continue
to use direct memory mapping. The original TIFFs and completed training results
are not modified. It also samples DLR candidate IDs without allocating a
full-image index array. Re-run the existing `RUN_CROSS_MODAL.ps1` launcher.
If decoding reports a missing compression codec, run `python -m pip install imagecodecs`.
