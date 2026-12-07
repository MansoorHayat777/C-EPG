$ErrorActionPreference='Stop'
$Project=(Get-Location).Path
python -m study_additional.self_test
if ($LASTEXITCODE -ne 0) { throw 'Self-test failed' }
python -m study_additional.run --project "$Project" --dataset BerlinHSISAR --validate-only
if ($LASTEXITCODE -ne 0) { throw 'Berlin validation failed' }
python -u -m study_additional.run --project "$Project" --dataset BerlinHSISAR
if ($LASTEXITCODE -ne 0) { throw 'Berlin run failed' }
