$ErrorActionPreference = 'Stop'
$Project = $PSScriptRoot
Set-Location $Project
$Py = Join-Path $Project '.venv\Scripts\python.exe'
if (!(Test-Path $Py)) { throw "Python venv missing: $Py" }
$Out = Join-Path $Project 'study_2027\final_checks'
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$Scripts = Join-Path $Out 'run_deployable_baselines.py'
$Audit = Join-Path $Out 'audit_pool_identity.py'
$Profiler = Join-Path $Out 'profile_full_pipeline.py'
foreach ($F in @($Scripts,$Audit,$Profiler)) { if (!(Test-Path $F)) { throw "Missing required script: $F" } }

try {
    Write-Host 'STEP 1 / 3: Read-only MUUFL pool identity audit'
    & $Py -u $Audit 2>&1 | Tee-Object -FilePath (Join-Path $Out 'pool_audit_console.log')
    if ($LASTEXITCODE -ne 0) { throw 'Pool audit failed' }

    Write-Host 'STEP 2 / 3: Deployable non-oracle conflict-aware budgets, five splits x three RF seeds'
    & $Py -u $Scripts --root data --out (Join-Path $Out 'deployable') 2>&1 | Tee-Object -FilePath (Join-Path $Out 'deployable_console.log')
    if ($LASTEXITCODE -ne 0) { throw 'Deployable controls failed' }

    Write-Host 'STEP 3 / 3: GPU and full-pipeline runtime profile'
    Write-Host 'This starts TWO full MUUFL PGPL training runs sequentially. Avoid other GPU training jobs during timing.'
    & $Py -u $Profiler --out (Join-Path $Out 'profile') --interval 2 2>&1 | Tee-Object -FilePath (Join-Path $Out 'profile_console.log')
    if ($LASTEXITCODE -ne 0) { throw 'Profile failed: inspect profile_console.log' }
} finally {
    $Downloads = Join-Path $env:USERPROFILE 'Downloads'
    New-Item -ItemType Directory -Force -Path $Downloads | Out-Null
    $Zip = Join-Path $Downloads 'Study2027_First_Three_Checks_Results.zip'
    if (Test-Path $Zip) { Remove-Item $Zip -Force }
    # Export audit/profiler summaries, not model checkpoints or original raw datasets.
    Compress-Archive -Path "$Out\*" -DestinationPath $Zip -CompressionLevel Optimal
    Write-Host "RESULTS ZIP: $Zip"
}
