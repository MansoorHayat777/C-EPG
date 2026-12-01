# Notes on Supplementary File S1

`Supplementary_File_S1/` is File S1 of the revised submission. Its `TRANSFORMATIONS.md` lists every change made to the working records when the file was assembled; items 13–16 concern this version: a neutral label in place of an internal one, the removal of an internal record of prior-work screening, three Houston 2018 seed files withheld under the data terms of the 2018 IEEE GRSS Data Fusion Contest (their SHA-256 are listed there), and regenerated checksums. `sha256sum -c SHA256SUMS.txt`, run inside `Supplementary_File_S1/`, verifies every file.

## Other notes

- The archive contains one empty directory, `followup_records/muufl_trento_controls_and_reports/study_2027/figures/revised_2026-11-08/`. Git does not store empty directories, so it is absent from a clone.
- Section, table and appendix numbers in `MANIFEST.md` refer to an earlier draft of the manuscript and do not match the numbering of the revised manuscript; the experiments are identified by the names in its first column.
