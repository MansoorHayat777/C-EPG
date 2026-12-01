# Supplementary File S1

Pre-Admission Resolution of Conflicting Pseudo-Labels for Few-Shot Hyperspectral-LiDAR Classification (M. Hayat).

## Layout
- `original_supplement/`: code, protocol metadata, seeds, run records and analysis tables of the original MUUFL and Trento experiments (commands and environment in its `README.txt`).
- `followup_code/`: source of the experiments added in the revision. `same_pipeline_runner/PROVENANCE.md` lists file hashes against the run manifests.
- `followup_records/`: run records, manifests and analysis reports of those experiments.
- `table19_check/`: recomputation of the class-level accuracy table.
- `figure_sources/`: scripts and inputs for Figures 2 and 3 and the paired-split figure.
- `MANIFEST.md`: per experiment, the code, protocol files and records present and how the code is tied to the runs.
- `DATASETS.md`: where to obtain each dataset. `TRANSFORMATIONS.md`: changes made to this copy. `SHA256SUMS.txt`: checksums.

## Reproducing
1. Obtain the datasets (`DATASETS.md`) and regenerate the split masks (`original_supplement/protocols/README_SPLITS.md`).
2. Original experiments: follow `original_supplement/README.txt`.
3. Follow-up MUUFL, Trento and Augsburg runs: use `followup_code/same_pipeline_runner/`; each run manifest records the exact command line.
4. Other follow-up experiments: see the README in the corresponding `followup_code/` folder.

No datasets, label maps or model checkpoints are included. Training results are reported over repeated matched splits.
