# Manifest: experiments in the paper versus files in this package

Status: **Complete** = code, protocol/seeds and records present. **Partial** = some of these present. **Absent** = nothing present.
Paper locations refer to the sections, tables and figures of the revised manuscript and of Supplementary File S2. Paths are relative to this folder. `orig/` = `original_supplement/`, `fu/` = `followup_records/`.

## Original experiments (MUUFL, Trento)

| Experiment (paper location) | Code | Protocol / seeds | Records | Status |
|---|---|---|---|---|
| C-EPG vs independent, MUUFL confirmation (Sec. 4.2, Tables 7 and 8, Figure 4; PGPL and C-EPG rows of Table 9; File S2 Section S8); masks to be regenerated, see `protocols/README_SPLITS.md` | `orig/main_epg.py`, `epg_module.py`, `train_epg.py`, `run_muufl_protocol.py`, `run_muufl_confirmation_stability.py` | `orig/protocols/MUUFL-Inductive-v1-confirmation/` | 30 runs in `orig/results/experiments/muufl_inductive_v1_confirmation_*` | Complete |
| C-EPG vs independent, Trento (Sec. 4.2, Tables 7 and 8, Figure 4; PGPL and C-EPG rows of Table 9; File S2 Section S8) | `orig/run_inductive_protocol.py` | `orig/protocols/Trento-Inductive-v1/` | 10 runs `trento_inductive_v1_{pgpl_baseline,competitive_epg}_*` | Complete |
| 2x2 ownership x budget (Sec. 4.3, Table 10, Figure 5) | `orig/run_factorial_controls.sh` | `orig/protocols/MUUFL-Inductive-v1/`, `Trento-Inductive-v1/` | 40 runs incl. `full_inference_map.npy`; figure: `figure_sources/build_fig_decomposition.py` | Complete |
| Mechanism diagnostics (Sec. 4.1, Figure 3, Tables 2 to 6) | `orig/analyze_conflicts.py`, `analyze_regime.py`, `analyze_mechanism_extended.py`, `analyze_pooled_mechanism.py`, `analyze_class_mechanism.py` | as above | `orig/paper_assets/analysis/*.csv`, `epg_labels.npy` per run; figure: `figure_sources/build_fig_chain.py` | Partial: scripts need the raw datasets under `data/`, which are not included; their CSV outputs are |
| Class-level diagnostics (Sec. 4.5, Table 12) | `orig/analyze_mechanism_extended.py` -> `class_matched.csv` | as above | prediction maps, labelled test masks; `class_table_check/` | Complete; all 17 entries recomputed before submission (max deviation 0); re-running needs regenerated masks |
| Calibration, ECE and Brier score (Sec. 4.5, Table 13) | pipeline | `orig/protocols/MUUFL-Inductive-v1-confirmation/`, `Trento-Inductive-v1/` | `summary.json` per run | Complete |
| Sensitivity sweeps (threshold, patch, budget x quota; Sec. 4.8, File S2 Section S7, Tables S9 to S11) | `orig/run_threshold_sweep.py`, `run_patch_curriculum_sweeps.py` | single split | `orig/paper_figure_inputs/*.csv` only | Partial: result tables, no per-run records |
| t-SNE and prediction-map figures (Sec. 4.9, Figures 8 to 10) | `orig/extract_stage_embeddings.py`, `generate_qualitative_insets.py` | - | need checkpoints and data | Partial: code only |
| Tables from records | `orig/paper_assets/latex/*.py`, `paper_assets/manuscript/make_tables.py` | - | - | Complete |
| Selection versus ownership schematic (Figure 1) | `figure_sources/fig1_selection_ownership.tex` (TikZ; compile with pdflatex) | - | - | Complete |
| Paired comparison by held-out split (Figure 4) | `figure_sources/build_fig_paired_splits.py` | - | `figure_sources/paired_results.csv` | Complete |

Note: `orig/paper_figure_inputs/classwise_accuracy.csv` is the confirmation-protocol class accuracy behind the class-wise accuracy figure (Figure 6); it is not the source of the class-level diagnostics (Table 12; development splits, 10% budget), which is `orig/paper_assets/analysis/class_matched.csv`.

## Follow-up experiments

`fc/` = `followup_code/`. "Linkage" states how the code was tied to the completed runs: **hash** = the file's SHA-256 equals the hash recorded with the runs, or the script is byte-identical to the copy archived with the results; **consistent** = protocol strings, policy names, seeds and sample counts in the script equal those in the records, which carry no code hash; **recovered** = the script is the one in the research repository, with no revision recorded at run time.

| Experiment (paper location) | Code | Protocol / seeds | Records | Linkage | Status |
|---|---|---|---|---|---|
| Same-pipeline MUUFL controls at the 10% budget: competitive (three seeds), post-admission, count-matched and budget controls (seeds 1337, 3407), budget controls (seed 2026); 15% and 20% budgets (Sec. 4.4, Table 11; File S2 Section S5, Tables S4 and S5; 15% and 20% budgets: File S2 Section S6) | `fc/same_pipeline_runner/` (entry script, selection module, selectors, dataset, config, network, launchers) | 655 run manifests with commit and per-file hashes in `fu/muufl_trento_controls_and_reports/study_2027/manifests/` | `SAME_PIPELINE.md`, `CLASS_BUDGET_DECOMPOSITION.md`, `EXTENSION_DOWNSTREAM.md`, paired CSVs | hash for every recorded source file | Complete |
| Same-pipeline MUUFL and Trento, single-seed runs of 6 to 8 November: post-admission (seed 2026), strict removal, size-matched, quota-preserving, count-matched (seed 2026), relabeling control, MUUFL label-blind and confirmation-split runs (Sec. 4.4, Table 11; File S2 Sections S5 and S6, Tables S4 and S5) | `fc/same_pipeline_runner/` in a later revision | manifests as above | `SAME_PIPELINE.md`, `CONFLICT_POLICIES.md`, `LABEL_BLIND_BUDGETS.md`, `BUDGET_LABEL_BLINDNESS.md`, `POOL_COMPOSITION.md` | hash for `train_epg.py`, `S2Enet.py` and, for the 7 to 8 November runs, `main_epg.py` and `selectors/common.py`; the recorded revisions of the other files are not available (`PROVENANCE.md`) | Partial: complete records, later code revision |
| Augsburg (Sec. 4.6; File S2 Section S6) | `fc/same_pipeline_runner/`, incl. `study_2027/scripts/prepare_augsburg.py`, `run_dataset_expansion.py`, `calibrate_thresholds.py` | manifests as above | `AUGSBURG_DOWNSTREAM.md`, paired CSV | hash for every recorded source file; launchers recovered | Complete |
| Trento label-blind (Sec. 4.4; File S2 Section S6) | `fc/same_pipeline_runner/` | manifests as above | `EXTENSION_DOWNSTREAM.md` | hash except `config_epg.py` (and `dataset_epg.py` for 11 runs) | Partial: complete records, later revision of one or two files |
| Learner and generator swaps (File S2 Section S6) | `fc/same_pipeline_runner/study_2027/scripts/run_generality_cpu.py`, `analyze_generality.py` | - | `GENERALITY.md` | recovered | Complete, revision not recorded |
| Selector timing and scaling (Sec. 4.7) | `fc/same_pipeline_runner/study_2027/scripts/run_scalability.py`, `analyze_overhead.py` | - | `OVERHEAD.md`, `tables/E5_*.json`, `logs_scalability.txt` | recovered | Complete, revision not recorded |
| Random Forest diagnostic (File S2 Section S5, Table S5) | `fu/rf_diagnostics_profile_pool_audit/run_deployable_baselines.py` | `deployable/protocol.json` | `deployable/` | hash | Complete |
| End-to-end profiling run (Sec. 4.7) | `fu/rf_diagnostics_profile_pool_audit/profile_full_pipeline.py` | - | `profile/` | hash | Complete (one run per configuration) |
| Pool reconstruction audit (Sec. 3.7; File S2 Section S7) | `fu/rf_diagnostics_profile_pool_audit/audit_pool_identity.py`, `fc/pool_audit_v2/` | - | `pool_audit/`, `fu/pool_audit_v2/` | hash (v1), consistent (v2) | Complete |
| Secondary-claim intervention, random-owner control (File S2 Section S5) | `fc/secondary_claim_intervention/` | `fu/secondary_claim_intervention/protocol.json` | `downstream_runs.csv`, `summary.*` | consistent | Complete |
| Houston 2018, original 75 runs (Sec. 4.6; File S2 Section S6, Table S6) | `fc/houston2018/original_75_runs/`: `main_epg.py`, `train_epg.py`, `dataset_epg.py`, installer, launcher | `fu/houston2018/Houston_protocol_lock.json` | 75-run CSV, `Houston_analysis.json` | hash for `main_epg.py`, `train_epg.py`, `dataset_epg.py`; the locked `epg_module.py` (`59fae71d...`) is not available | Partial: complete records, one source file unavailable |
| Houston 2018, isolated replication of the 75 runs (File S2 Section S6; Appendix A) | `fc/houston2018/replication_20261110/` (all source files) | `fu/houston2018_replication_20261110/protocol_lock.json` | run-level CSV, 75 logs, `analysis.json` | hash for all four locked files; `epg_module.py` (`23392e31...`) is not the historical file | Complete |
| Berlin HSI-SAR adaptation (Sec. 4.6; File S2 Section S6, Table S7) | `fc/crossmodal_berlin_dlr/` (revision 1.1) | `fu/crossmodal_berlin_dlr/BerlinHSISAR/split_*/protocol_audit.json` | 60 runs | consistent; same code path in both archived revisions | Complete |
| DLR Berlin, DLR Munich (Sec. 4.6; File S2 Section S6, Table S7) | same script | `fu/crossmodal_berlin_dlr/DLR*/split_*/protocol_audit.json` | 120 runs | the records do not name which of two archived revisions ran; they differ in DLR loading and candidate sampling | Partial: complete records, revision unconfirmed |
| FixMatch-style adaptation, Berlin and NYUv2 (Sec. 4.6; File S2 Section S6, Table S8) | `fc/fixmatch_style_berlin_nyuv2/initial_release/` | `fu/fixmatch_style_berlin_nyuv2/results/<dataset>/split_*/protocol.json` | 150 runs | consistent | Complete |
| Strict-removal policy and selector audit in that framework (File S2 Section S6, Table S8) | `fc/fixmatch_style_berlin_nyuv2/selector_audit_and_strict_removal_patch/` | as above | 30 runs; `selector_audit/` | consistent | Complete |
| Wetland HSI-only Random Forest diagnostic (Sec. 4.6; File S2 Section S6) | `fu/wetland_hsi_rf/code/` | `results/<config>/run.log`, `diagnostic_split_*.json` | `fu/wetland_hsi_rf/results/` | consistent | Complete |

Every row has complete run records. "Partial" refers only to source revision or data availability.

The following analyses added in the revision are not in this package but in the folder `revision/` of the public repository https://github.com/MansoorHayat777/C-EPG, which also holds this package (Appendix A): the support vector machine and Random Forest rows of Table 9; Tables 14 and 15; Figure 7; File S2 Sections S1 to S4, S9 and S10; the three-seed comparison of independent selection and competitive assignment (Sections 4.3 and 4.4, Table 11); and the pool quality and class coverage of the budget controls (Section 4.4).

## Not included by design
Raw datasets and anything from which ground-truth label maps can be reconstructed (label masks, dataset index files); model checkpoints; internal drafting notes; reports that the author's own audit marked incorrect or outdated; pilot runs and analyses of datasets that the paper does not report; superseded figure drafts. `DATASETS.md` names the source of each dataset, and `original_supplement/protocols/README_SPLITS.md` explains how to regenerate the masks.

## Integrity
`SHA256SUMS.txt` lists the checksum of every file in this package. `TRANSFORMATIONS.md` documents the changes made to this copy, including the redaction of local paths; hashes embedded inside run manifests refer to the files as they were on the author's machine.
