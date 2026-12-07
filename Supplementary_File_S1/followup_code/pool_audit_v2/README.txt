REPRODUCIBILITY AUDIT

1. Extract this ZIP to the root of <WORKSPACE>\Downloads\PGPL-main\PGPL-main
2. In the repo root, run: powershell -ExecutionPolicy Bypass -File .\RUN_REPRO_NOVELTY.ps1

The audit is read-only. It does not patch the trained model or alter historical data.
The report documents a deterministic reference ranking policy, but does not assert
that this alone resolves historical differences. The absence of original cache
arrays or normalization inputs may prevent a definitive replay.

