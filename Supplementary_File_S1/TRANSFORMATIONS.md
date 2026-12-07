# Transformations applied to this submission copy

The records in this package are copies of the author's result archives. The following changes were made for privacy and licensing; nothing else was edited.

1. Local workspace paths: every occurrence of the local Windows user directory was replaced by `<WORKSPACE>` (3070 occurrences in 701 text files: JSON, logs, Markdown). Numerical content is unchanged.
2. One folder-name string in `original_supplement/generate_qualitative_insets.py` was replaced by `upload_dir`.
3. Removed: a dataset index file for Houston 2018 (pixel coordinates of the training and evaluation samples; its hashes remain in `Houston_protocol_lock.json`).
4. Removed: duplicate copies of analysis reports, reports marked incorrect or outdated by the author's audit, internal notes, and superseded figure drafts.
5. Archive members with Windows path separators were extracted to normal directories.

Consequence: checksums of the edited text files differ from those of the unmodified archives, and hashes recorded inside run manifests refer to the unmodified files. `SHA256SUMS.txt` gives the checksums of this copy.

## Follow-up code added later (`followup_code/`)
6. The original script packages were copied without code changes. Compiled caches (`__pycache__`), one internal note and the superseded revision 1 of the cross-modal runner were left out; revision 1 differs from the included revision 1.1 only in DLR TIFF loading and DLR candidate sampling.
7. Local user paths were replaced by `<WORKSPACE>` in two documentation files (2 occurrences). No Python source was edited.

## Final consolidation
8. Ground-truth-bearing files removed: 30 mask files (`support_mask.mat`, `test_mask.mat`) under `original_supplement/protocols/`. Their hashes remain in each `metadata.json`; `protocols/README_SPLITS.md` gives the regeneration recipe.
9. Same-pipeline source (`followup_code/same_pipeline_runner/`): files copied from the recovered repository archive. `main_epg.py`, `dataset_epg.py` and `config_epg.py` are stored with LF line endings, the form whose SHA-256 equals the hash recorded in the run manifests; no other change. Scripts for drafting, figure drafts, unreported profiling and unreported datasets were left out.
10. Houston: historical `main_epg.py` added under `followup_code/houston2018/original_75_runs/`; the complete source and records of the isolated replication added under `followup_code/houston2018/replication_20261110/` and `followup_records/houston2018_replication_20261110/`. Local user paths in its 75 logs and in `FILE_HASHES.csv` were replaced by `<WORKSPACE>`; no Python file was edited.
11. Removed as outside the reported experiments: Houston pilot logs and summary, reports on datasets not used in the paper, a folder of recent working logs.

## Text edits for the journal version
12. The project label used in README headings, in the file names of result archives expected by the launcher scripts, in one output figure name and in one docstring was replaced by a neutral label (`Study2027`) or removed. No numerical result was edited.

## Revised submission and public release
13. A remaining internal label was replaced by a neutral one (`study`, `follow-up`, `class-budget`, `post-admission comparison`) in all file contents and in file and folder names, including source files and run records. SHA-256 values recorded inside run manifests and provenance files refer to the files before this replacement. No numerical result was edited.
14. Removed: an internal record of the prior-work screening made during the study, and one paragraph of an internal note in `followup_code/pool_audit_v2/README.txt`.
15. Withheld under the data terms of the 2018 IEEE GRSS Data Fusion Contest: the three Houston 2018 seed files of the pilot (pixel coordinates with class labels), `seeds_s42.json` (SHA-256 ba6ad963c3227484a4677b143892e96451dc4ef0930e3d42be6b1673e1096614), `seeds_s123.json` (874a97d05e1c0ed8e2a39719acaab06e1ccb0d66aaa9103e5c84f13a96339224) and `seeds_s2021.json` (49b7e45e1f4e180a65b8735911a757c5a93fe292418d44d5afd1541e04037dfa).
16. `SHA256SUMS.txt` was regenerated for this copy.
17. Documentation and launchers edited for this version: the paper locations in `MANIFEST.md` and the figure list in `README.md` follow the numbering of the revised manuscript and of Supplementary File S2, and `README.md` describes `followup_code/` as the source of the follow-up experiments; wording that referred to the peer-review process or to passing files on during the study was removed or made neutral in `MANIFEST.md`, this file, `original_supplement/README.txt` (which now also restates the author notices of the three PGPL files whose headers were removed), four README files under `followup_code/` and the launchers `followup_code/pool_audit_v2/RUN_REPRO_NOVELTY.ps1` (which no longer copies two notes that are not part of this package) and `followup_records/wetland_hsi_rf/code/RUN_WETLAND_V3_ALL.ps1`. In the recovered scripts of `followup_code/same_pipeline_runner/study_2027/scripts/` (no hash recorded at run time, see `PROVENANCE.md`), a step of `refresh_all_analyses.py` that calls a script not included here was removed and an internal tag was removed from the docstring of `analyze_overhead.py`. In `figure_sources/build_fig_paired_splits.py` the figure number in the docstring and final message was updated, the figure is written as `fig3_split_level` (the file name of Figure 4 in the manuscript source) instead of `Figure3_Recreated_Study2027`, and the final message contains ASCII characters only. The folder with the recomputation of the class-level table was renamed `class_table_check/`, with its script `verify_class_table.py` and its output `class_table_independent_check.csv`, and the references to it were updated. `figure_sources/fig1_selection_ownership.tex`, the TikZ source of Figure 1 of the revised manuscript, was added. No numerical result and no source file whose hash is recorded in a run manifest or in `PROVENANCE.md` was changed.
