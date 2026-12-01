$ErrorActionPreference = 'Stop'
$Project = (Get-Location).Path
$Script = Join-Path $Project 'audit_pool_identity_v2.py'
$Out = Join-Path $Project 'study_2027\final_repro_novelty'
$Downloads = Join-Path $env:USERPROFILE 'Downloads'
if (!(Test-Path $Script)) { throw "Not found: $Script" }
New-Item -ItemType Directory -Force -Path $Out | Out-Null
Write-Host 'Auditing historical MUUFL pool identities (read only)...'
& python $Script --repo $Project --out (Join-Path $Out 'pool_audit')
if ($LASTEXITCODE -ne 0) { throw 'Python audit failed.' }
Copy-Item (Join-Path $Project 'NEAREST_PRIOR_WORK_AND_NOVELTY.md') $Out -Force
$Existing = Join-Path $Project 'study_2027\reports\CLOSEST_MECHANISMS.md'
if (Test-Path $Existing) { Copy-Item $Existing $Out -Force }
$Trace = Join-Path $Project 'study_2027\reports\POOL_IDENTITY_TRACE.md'
if (Test-Path $Trace) { Copy-Item $Trace $Out -Force }
$Zip = Join-Path $Downloads 'Study2027_Repro_Novelty_Results.zip'
if (Test-Path $Zip) { Remove-Item $Zip -Force }
Compress-Archive -Path (Join-Path $Out '*') -DestinationPath $Zip -Force
Write-Host "COMPLETE. Upload: $Zip"
