# Read-only MUUFL pool audit

Examined repository: `<WORKSPACE>\Downloads\PGPL-main\PGPL-main`

The canonical score ordering is float64 cost ascending, then pixel ID ascending.
Historical results were preserved. This audit does not declare the discrepancies fixed.

## MUUFL_rho010_s123
Status: **HISTORICAL_OUTPUT_MISSING**
Historical run: `muufl_inductive_v1_pgpl_baseline`
Saved run selections: not found
Source: `not found`

## MUUFL_rho005_s2021
Status: **HISTORICAL_OUTPUT_MISSING**
Historical run: `muufl_inductive_v1_epg_topk_005`
Saved run selections: not found
Source: `not found`

## Cached selection files discovered
90 candidate cache files inventoried. Their paths and array metadata appear in `audit.json`.

## Interpretation
Differences of approximately 6e-8 near the cutoff are consistent with normalization/precision sensitivity, but not proof. The original cache/run pairing and full numeric replay are needed.

Do not overwrite historical masks or retroactively update reported results. Use any fixed selector for new runs only, with a documented version.