$ErrorActionPreference = 'Stop'
if (!(Test-Path '.\main_epg.py')) { throw 'Run from PGPL project root.' }
$Python = '.\.venv\Scripts\python.exe'
if (!(Test-Path $Python)) { throw 'Missing project virtualenv Python' }
Write-Host 'INSTALLING SELECTOR CONTROLS WITH SOURCE BACKUPS'
& $Python .\install_houston_controls.py
if ($LASTEXITCODE -ne 0) { throw 'Patch failed, training not started.' }
Write-Host 'DRY-RUN TESTS'
& $Python .\run_houston_controls.py --dry-run
if ($LASTEXITCODE -ne 0) { throw 'Preflight failed, training not started.' }
Write-Host 'START FULL MULTIMODAL CONTROL EXPERIMENTS (RESUMABLE)'
& $Python .\run_houston_controls.py
if ($LASTEXITCODE -ne 0) { throw 'Experiment stopped on error. Inspect houston2018_controls/logs.' }
$Out = Join-Path $env:USERPROFILE 'Downloads\Houston2018_Controls_Results.zip'
$Path = 'study_2027\houston2018_controls'
Compress-Archive -Path "$Path\*" -DestinationPath $Out -Force
Write-Host "RESULTS SAVED: $Out"
