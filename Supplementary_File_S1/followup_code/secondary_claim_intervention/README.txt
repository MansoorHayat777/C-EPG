MUUFL novelty experiments, self-contained diagnostic.

Experiment A: conflict-intensity intervention. Preserve best-cost claim, deterministically remove secondary claims at rates 0/25/50/75/100%, then compare pre-admission vs post-admission and a random-owner fixed-quota control. This directly manipulates claim ambiguity but can also alter class budgets and composition, so it does not identify pure conflict intensity effects.

Experiment B: 3x3 ownership x budget factorial on unchanged natural claim graph. Ownership = minimum reliability cost, maximum reliability cost, deterministic hash. Budgets = owned-class quotas, uniform quotas with matched total, independent-claim-proportional quotas with matched total. Quotas may be infeasible for alternative ownership; actual admitted counts logged. Distinguishes policies and measures downstream effect, but is not a fully controlled causal estimate when quota feasibility changes.

All training here uses RF on HSI PCA features plus normalized LiDAR, not full neural PGPL. Five support splits x three model seeds. Fixed heldout pixel mask, test labels never enter selection or PCA fit. Ground-truth diagnostic purity computed only after pool selection, for pixels with known GT outside test. No claim of independent geographic acquisition or of proving novelty.

Run in PowerShell after extracting into PGPL project:
powershell -ExecutionPolicy Bypass -File .\RUN_NOVELTY_BOTH.ps1

Outputs: study_2027/novelty_experiments/{downstream_runs.csv,pool_audit.csv,summary.json,summary.txt,protocol.json,run.log}. ZIP to Downloads.

This does NOT modify core project modules, does NOT need the Houston control patch, and can run while Houston training is active. It will compete for CPU/RAM; reduce parallel load if resource contention is high.
