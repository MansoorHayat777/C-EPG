# Revision analyses

Code and records of the analyses added in the first revision of the manuscript. Section names refer to the revised manuscript.

## What is here

| Analysis | Manuscript | Code (`scripts/`) | Records (`records/`) |
|---|---|---|---|
| Pool tracking during progressive self-training: class distribution, contested instances and purity of the pool in each of 28 recorded states, correct and wrong pseudo-labels per expansion round | *Class-level behavior and calibration* (paragraphs on the class distribution during self-training and on minority classes, with their table and figure) | `pool_logging_launcher.py`, `run_gpu_queue_as_run.py --job g1`, `analyze_gpu_runs.py`, `make_revision_tables_figures.py` | `gpu/manifests/elec_g1_*`, `gpu/logs/`, `gpu/analysis/g1_*.csv`, `gpu/analysis/GPU_SUMMARY.md` |
| Independent selection versus competitive assignment at a 10% budget with three model seeds per MUUFL split (OA, AA, κ) | *Ownership resolution versus admission budget* and *Where ownership is resolved* | as above | `gpu/analysis/run_metrics.csv`, `gpu/analysis/GPU_SUMMARY.md` |
| Modality weight λ, full pipeline retrained at λ ∈ {0.01, 0.04, 0.25, 1}; the λ = 0.04 runs are the seed-2026 pool-tracking runs | *Sensitivity analyses* (modality weight) | `build_lambda_caches.py`, `run_gpu_queue_as_run.py --job g2`, `analyze_gpu_runs.py`, `make_revision_tables_figures.py` | `gpu/manifests/elec_g2_*` and `gpu/manifests/elec_g1_*_m2026`, `gpu/analysis/g2_lambda.csv`, `gpu/analysis/g1_pool_dynamics.csv` (pool states of all 100 runs), `lambda_cache_hashes/` |
| Initial pool over λ ∈ {0, 0.01, …, 10, ∞} | *Sensitivity analyses* (modality weight); Section S9 and Table S12 of File S2 | `cpu_reviewer_analyses.py`, `summarize_cpu_analyses.py`, `make_supplement_s9_s10_tables.py` | `cpu/SUMMARY.md`, `cpu/pools.csv`, `cpu/verify.csv` |
| Tie-breaking: exact ties among contested instances, near-tie rules, ties at the admission cut-off (all fifteen splits) | *Sensitivity analyses* (tie-breaking); Section S1 and Table S1 | `cpu_reviewer_analyses.py`, `admission_tie_check.py`, `ties_confirmation.py`, `make_supplement_tables.py` | `cpu/ties.csv`, `cpu/admission_ties.csv`, `cpu/ties_confirmation.csv`, `cpu/SUMMARY.md` |
| Consistent multimodal reference; class-dependent cost normalization | *Sensitivity analyses*; Sections S2–S3 and Tables S2–S3 | `cpu_reviewer_analyses.py`, `make_supplement_tables.py` | `cpu/pools.csv`, `cpu/SUMMARY.md`, `cpu/run_rf.log` |
| Contested candidates per class before admission | *Class-level behavior and calibration*; Section S10 and Table S13 | `cpu_reviewer_analyses.py`, `make_supplement_s9_s10_tables.py` | `cpu/classwise.csv` |
| Purity gain of the initial pool versus accuracy gain | *Where ownership is resolved* (purity and accuracy); Section S4 and Figure S1 | `purity_oa_correlation.py`, `purity_oa_with_lambda.py`, `make_purity_oa_figure.py` | `cpu/purity_oa_pairs.csv`, `cpu/purity_oa_correlation.json`, `cpu/purity_oa_with_lambda.json` |
| Pool quality and class coverage of the budget controls | *Where ownership is resolved* (practical advantages) | `budget_controls_pools.py` | `cpu/budget_controls_pools.csv` |
| Comparison with other methods (support vector machine, Random Forest, PGPL, C-EPG) | *Comparison with other methods* (Methods and Downstream classification) and its table | `sota_cpu_baselines.py`, `make_sota_table.py` | `comparison/cpu_baselines.csv`, `comparison/sota_summary.csv`; the PGPL and C-EPG runs are the main-comparison records of File S1 |

`source/` holds the ten pipeline files used by all 100 GPU runs (40 pool-tracking and 60 modality-weight runs); the manifests record their SHA-256 at run time (field `source_sha256`), and the eleventh hashed file is the recorder `scripts/pool_logging_launcher.py`. In this release an internal label was replaced by a neutral one in identifiers, comments, paths and records (item 13 of `../Supplementary_File_S1/TRANSFORMATIONS.md`); this changes the SHA-256 of `main_epg.py`, `epg_module.py`, `dataset_epg.py`, `config_epg.py`, and every other hashed file matches its manifest byte for byte. `source/` also holds three files the pipeline imports that the manifests do not hash, in the versions present when the runs were made: `module.py`, `mpsc_loss.py` and `study_2027/selectors/__init__.py`, which re-exports `select_pseudolabels` from `common.py`. `SHA256SUMS.txt` lists the SHA-256 of every other file in this folder (check with `sha256sum -c SHA256SUMS.txt`).

## Runs and validation

The 100 runs were made by `scripts/run_gpu_queue_as_run.py`. `scripts/run_gpu_queue.py` is a later revision of the same queue, written after the runs had started; it builds the same commands and adds a single-queue lock (Windows only, `msvcrt`), a check that the pipeline sources do not change during a queue, and three more hashed files.

Every GPU run has a manifest in `records/gpu/manifests/` with the exact command line, the hashes of the candidate cache, of the expected selection, of the split protocol files and of the pipeline sources, the environment, the GPU, the run time and the validation result. All 100 runs are `VALIDATED`: the admitted initial pool equals the selector's output exactly, and the pool record contains the initial and final states. `records/gpu/analysis/run_metrics.csv` gives OA, AA and κ of every run at full precision. `records/gpu/queue.log` is the console output of the queue; for the 30 pool-tracking runs that repeat an archived run with the same command (all 20 seed-2026 runs and the 10 competitive MUUFL runs with seeds 1337 and 3407), it prints the archived OA and the difference.

In the copies of the manifests and logs, the path of the working tree is replaced by `<WORKSPACE>` and the user directory by `<HOME>`, and the logs are converted to UTF-8; nothing else was changed.

## Not included

Datasets, ground-truth label maps, split masks, model checkpoints and candidate-cost caches are not included. The pixel-level pool records written by `pool_logging_launcher.py` are also withheld, because they store the ground-truth class of every pool member; `records/gpu/analysis/` contains the per-class aggregates derived from them, which are what the manuscript reports. Re-running the queue writes the pixel-level records again.

## Re-running

The scripts were run on Windows (PowerShell) from the root of the original working tree, with the files of `scripts/` in `electronics_revision/scripts/` (each script locates the root two folders above itself). They wrote to `electronics_revision/results/` and `electronics_revision/caches/`; the GPU runs wrote to `results/experiments/` and `models/experiments/` at the root. They expect:

1. the files in `source/` at the root of the tree;
2. under `protocols/`, the split folders of [`../Supplementary_File_S1/original_supplement/protocols/`](../Supplementary_File_S1/original_supplement/protocols/), with `support_mask.mat` and `test_mask.mat` regenerated in each split folder as described in its `README_SPLITS.md` (the masks are not distributed); check regenerated masks against the array hashes in each split's `metadata.json`. The mask hashes in the run manifests are hashes of the original `.mat` files and are not reproduced by regenerated files;
3. the datasets under `data/` ([`../Supplementary_File_S1/DATASETS.md`](../Supplementary_File_S1/DATASETS.md));
4. the selector-only candidate caches under `study_2027/results/selector_only/`, written by `study_2027/scripts/run_selector_analysis.py` of [`../Supplementary_File_S1/followup_code/same_pipeline_runner/`](../Supplementary_File_S1/followup_code/same_pipeline_runner/); `cpu_reviewer_analyses.py` and `build_lambda_caches.py` recompute the costs and stop if they differ from these caches;
5. for `purity_oa_correlation.py`, `study_2027/tables/E2_MATCHED_BUDGET.csv` from [`../Supplementary_File_S1/followup_records/muufl_trento_controls_and_reports/`](../Supplementary_File_S1/followup_records/muufl_trento_controls_and_reports/).

[`GPU_RUNS.md`](GPU_RUNS.md) lists the commands as they were run and the recorded run times. Training is not bit-wise deterministic, so re-runs reproduce the validated initial pools exactly but the accuracies only up to run-to-run variation.
