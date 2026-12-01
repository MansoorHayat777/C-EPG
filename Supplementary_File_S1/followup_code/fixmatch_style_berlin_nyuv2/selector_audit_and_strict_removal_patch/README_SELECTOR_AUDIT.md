# Selector audit and targeted removal-only control

## Confirmed from the uploaded result archive

- All **30 dataset/split/model-seed units** have identical independent vs post-admission **selection hashes at all 10 refreshes** (300 refresh pairs). Their reported metrics match as well.
- Initial multi-claim rates range **29.4%–41.5%** for Berlin and **80.0%–88.7%** for NYUv2; these are **candidate-overlap rates, not admission-collision rates**.
- Source inspection confirms independent uses **ascending class order with last writer** while post-admission uses **minimum `-log(p)` cost among the classes that actually admitted** an instance.
- A deliberately collided synthetic probability matrix yields **30 admitted collisions** and **12 independent/post label disagreements**, proving the code paths are distinct when the admission sets make them distinct.
- The archive lacks per-class admitted masks and model checkpoints, so the archived hashes **do not prove that admitted collisions were zero**. The checkpoint replay measures this directly at epoch 0. Later-epoch weights were not saved, so later collision counts cannot be reconstructed from the archive alone.
- Existing `uncontested_first` is **not a strict removal-only comparator**. It preferentially selects uncontested examples and then **backfills contested** examples to fill its owned-class quota. The new `strict_removal_only` removes *all multi-claimed instances*, applies the original eligibility budget, and **does not backfill**.

## Usage (Windows / PowerShell)

1. Extract this ZIP into your existing **PGPL project root**, where `study_additional` is already installed and where the 150 completed runs and 30 warm-up checkpoints remain available. The new files are contained in `selector_audit_patch`; extracting won't overwrite source files.
2. Open PowerShell in that project root.
3. To audit actual initial admissions **without training**:

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\RUN_SELECTOR_AUDIT_AND_STRICT_BASELINE.ps1 -AuditOnly
   ```

4. To audit and run **only the new strict-removal-only baseline**, 5 splits x 3 seeds x 2 datasets = **30 new runs**:

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\RUN_SELECTOR_AUDIT_AND_STRICT_BASELINE.ps1
   ```

The launcher copies the original `run.py` and `self_test.py` into `study_2027\remaining_experiments\source_backup_before_selector_audit` on first run. It updates the code to add one *new* method but leaves existing methods and their saved metrics untouched. It creates `Downloads\Study2027_Selector_Audit_And_Strict_Removal_Results.zip` even if training fails after the audit.

## What to inspect and report

`study_2027\remaining_experiments\selector_audit\epoch0_admission_collision_audit.csv` records the **actual number of admitted collisions** and whether the computed independent/post hashes match the previously saved epoch-0 outputs for all 30 shared warm-ups. Require `all_recorded_replayed=true` before interpreting the archive.

The strict-removal-only control will have fewer pseudo-labels and a different pool composition. It is an important reviewer control but **not count matched**. Do not infer the ownership operator's causal effect from this comparison.

## Experimental scope

The experiments remain a FixMatch-*style* feature-based adapter, not the original FixMatch or official NYUv2 segmentation protocol. Their neutral or negative outcomes must remain in the research record. **Do not change eligibility gates or tune thresholds to manufacture admitted collisions.** A policy-identical outcome is a legitimate result if no admission conflict occurred.
