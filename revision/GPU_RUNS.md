# GPU runs of the revision

| Run | Manuscript | Design | Runs | Recorded time (one RTX 5090) |
|---|---|---|---|---|
| G1, pool tracking | *Class-level behavior and calibration*; *Ownership resolution versus admission budget*; *Where ownership is resolved* | independent selection vs competitive assignment, ρ = 10%, λ = 0.04 (archived candidate caches); five development splits; model seed 2026 on MUUFL and Trento, plus seeds 1337 and 3407 on MUUFL. The training pool is recorded after every expansion and refinement step. | 40 | 1.96 h |
| G2, modality weight | *Sensitivity analyses* (modality weight) | λ ∈ {0.01, 0.25, 1} × {independent, competitive} × 5 splits × {MUUFL, Trento}, model seed 2026. The λ = 0.04 cell is the G1 seed-2026 run (same command and cache bytes). | 60 | 2.52 h |

Recorded run times (field `seconds` in the manifests): MUUFL 2.6–4.4 min per run (mean 3.3), Trento 1.7–1.9 min. All 100 runs ran in one queue, one job at a time.

The λ caches were built on the CPU with `build_lambda_caches.py`; the λ = 0.04 caches it builds equal the archived caches byte for byte. Their input hashes are in `records/lambda_cache_hashes/`; the caches themselves are not included.

## Commands as run (PowerShell, from the root of the working tree)

In the working tree the queue script was `electronics_revision\scripts\run_gpu_queue.py`; that version is included here as `scripts/run_gpu_queue_as_run.py`.

```powershell
python electronics_revision\scripts\build_lambda_caches.py

# print the 100 commands without running anything
python electronics_revision\scripts\run_gpu_queue.py --job all --seeds 2026,1337,3407 --dry-run

# all runs, in order: G1 seed 2026 (20 runs) -> G2 (60) -> G1 MUUFL seeds 1337/3407 (20)
python -u electronics_revision\scripts\run_gpu_queue.py --job all --seeds 2026,1337,3407 | Tee-Object -FilePath electronics_revision\results\gpu\queue.log -Append

# analysis (CPU)
python electronics_revision\scripts\analyze_gpu_runs.py
python electronics_revision\scripts\make_revision_tables_figures.py
```

## What the queue checks

- The first 20 runs (G1, seed 2026) use the command of archived runs of the same pipeline; after each, the queue prints the archived OA and the difference. Training is not bit-wise deterministic, and runs on identical pools have differed by up to 8.28 pp, so differences of several points are expected; a consistent large shift in one direction would indicate changed source files.
- Every run is validated: the admitted pool must equal the expected selection exactly, and the pool record must contain the initial and final states. A mismatch marks the job `FAILED`, and the queue continues with the next one.
- Re-running the same command resumes the queue: `VALIDATED` jobs are skipped, and a crashed job's partial folder is renamed `…__incompleteN` (never deleted) before it re-runs.
