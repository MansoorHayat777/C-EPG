param([switch]$AuditOnly)
$ErrorActionPreference = 'Stop'
$Project = (Get-Location).Path
$Src = Join-Path $Project 'selector_audit_patch\study_additional'
$Dst = Join-Path $Project 'study_additional'
$Output = Join-Path $Project 'study_2027\remaining_experiments'
$Backup = Join-Path $Output 'source_backup_before_selector_audit'
$Zip = Join-Path $env:USERPROFILE 'Downloads\Study2027_Selector_Audit_And_Strict_Removal_Results.zip'
function Check([string]$Stage) {
    if ($LASTEXITCODE -ne 0) { throw "$Stage failed with exit code $LASTEXITCODE" }
}
if (!(Test-Path (Join-Path $Dst 'run.py'))) { throw 'Install the original remaining-experiments project first.' }
if (!(Test-Path $Src)) { throw 'Extract this ZIP into the PGPL project root first.' }
if (!(Test-Path (Join-Path $Output 'warmup'))) { throw 'Saved warm-up checkpoints are missing. The audit needs your original checkpoints.' }
if (!(Test-Path (Join-Path $Output 'results'))) { throw 'Original completed results are missing.' }
New-Item -ItemType Directory -Force -Path $Backup | Out-Null
if (!(Test-Path (Join-Path $Backup 'run_original.py'))) {
    Copy-Item (Join-Path $Dst 'run.py') (Join-Path $Backup 'run_original.py')
    Copy-Item (Join-Path $Dst 'self_test.py') (Join-Path $Backup 'self_test_original.py')
}
Copy-Item (Join-Path $Src 'run.py') (Join-Path $Dst 'run.py') -Force
Copy-Item (Join-Path $Src 'inspect_selector.py') (Join-Path $Dst 'inspect_selector.py') -Force
Copy-Item (Join-Path $Src 'self_test.py') (Join-Path $Dst 'self_test.py') -Force
try {
    Write-Host '=== Selector unit test: verify independent/post differ if admissions collide ==='
    python -m study_additional.self_test; Check 'self-test'
    Write-Host '=== Replay initial admissions from real warm-up checkpoints ==='
    python -u -m study_additional.inspect_selector --project "$Project" --dataset both
    Check 'real admission audit'
    $auditJson = Join-Path $Output 'selector_audit\summary.json'
    if (Test-Path $auditJson) { Get-Content $auditJson }
    if (!$AuditOnly) {
        Write-Host '=== New control ONLY: strict removal, never backfill contested samples ==='
        Write-Host 'Existing five selection policies will not be rerun.'
        python -u -m study_additional.run --project "$Project" --dataset BerlinHSISAR --methods strict_removal_only
        Check 'Berlin strict removal'
        python -u -m study_additional.run --project "$Project" --dataset NYUv2_RGBD --methods strict_removal_only
        Check 'NYUv2 strict removal'
    }
}
finally {
    $Temp = Join-Path $env:TEMP 'Study2027_Selector_Audit_Export'
    if (Test-Path $Temp) { Remove-Item $Temp -Recurse -Force }
    New-Item -ItemType Directory -Force -Path $Temp | Out-Null
    if (Test-Path (Join-Path $Output 'selector_audit')) {
        Copy-Item (Join-Path $Output 'selector_audit') (Join-Path $Temp 'selector_audit') -Recurse -Force
    }
    if (Test-Path (Join-Path $Output 'results')) {
        Copy-Item (Join-Path $Output 'results') (Join-Path $Temp 'results') -Recurse -Force
    }
    if (Test-Path $Zip) { Remove-Item $Zip -Force }
    Compress-Archive -Path (Join-Path $Temp '*') -DestinationPath $Zip -CompressionLevel Optimal
    Write-Host "Results package: $Zip"
}
