THREE FINAL VERIFICATION TASKS

These experiments were assembled using the Houston source ZIP, the MUUFL novelty
experiment code, and existing saved audit/report outputs available in this chat.
The project root must already contain the author's PGPL repository and raw MUUFL files.

ONE COMMAND:
  powershell -ExecutionPolicy Bypass -File .\RUN_FIRST_THREE_CHECKS.ps1

STEP 1: audit_pool_identity.py
  Read-only. Inspects the two historical MUUFL selection discrepancies and
  inventories available saved selection arrays. It does NOT silently call them
  resolved or modify historical results. Reconciliation requires consistent
  float64 tie-breaking and exact ID/label parity.

STEP 2: run_deployable_baselines.py
  Independent, post-admission, proposed, and three conflict-aware budget policies
  using class quota calculations from claims rather than proposed-derived quotas.
  Five support splits and three Random Forest model seeds. This is a HSI+LiDAR
  DIAGNOSTIC only, NOT a full PGPL neural-training comparison. Unequal class
  counts are explicitly reported. Some control policies can coincide with the
  proposed solution because of their definition, which is not proof of novelty.

STEP 3: profile_full_pipeline.py
  Preflights and trains one complete MUUFL PGPL independent run, then one
  proposed run; samples NVIDIA device utilization and GPU allocated memory from
  nvidia-smi, plus optional psutil process RSS. The samples are SYSTEM-WIDE,
  not attributable to a specific process if other GPU workloads run.
  Profiles one training seed per method, not a statistically replicated benchmark.
  This does NOT patch source files. The current main_epg.py is checked via dry-run.
  If the dry-run fails, the run stops and the logs will show why.

OUTPUT:
  study_2027/final_checks/
  Downloads/Study2027_First_Three_Checks_Results.zip

Safety: Does not overwrite PGPL source or old reports. Creates new experiment
names for profiling. Avoid running other training on the same GPU simultaneously.
