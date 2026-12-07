# Notes on Supplementary File S1

`Supplementary_File_S1/` is File S1 of the revised submission. Its `TRANSFORMATIONS.md` lists every change made to the working records when the file was assembled; items 13–17 concern this version: a neutral label in place of an internal one, the removal of an internal record of prior-work screening, three Houston 2018 seed files withheld under the data terms of the 2018 IEEE GRSS Data Fusion Contest (their SHA-256 are listed there), regenerated checksums, and edits to documentation and launchers (paper locations in `MANIFEST.md` updated to the revised manuscript, working-note wording removed, the class-level table check renamed `class_table_check/`) together with the added TikZ source of Figure 1. `sha256sum -c SHA256SUMS.txt`, run inside `Supplementary_File_S1/`, verifies every file.

## Other notes

- The archive of File S1 as first submitted contained one empty directory, `followup_records/muufl_trento_controls_and_reports/study_2027/figures/revised_2026-11-08/`. Neither Git nor the regenerated archive stores empty directories, so it is absent here.
- The paper locations in `MANIFEST.md` follow the numbering of the revised manuscript (sections, tables and figures of the main text) and of Supplementary File S2 (sections and tables with the prefix S).
