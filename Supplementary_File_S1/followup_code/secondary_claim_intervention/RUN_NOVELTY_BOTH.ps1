$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$Py = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (!(Test-Path $Py)) { throw "Missing virtual environment: $Py" }
& $Py -c 'import numpy, scipy, sklearn; print("Dependencies OK")'
if ($LASTEXITCODE -ne 0) { throw 'Missing packages. Install numpy scipy scikit-learn in the .venv first.' }
$Dir = 'study_2027\novelty_experiments'
New-Item -ItemType Directory -Force -Path $Dir | Out-Null
& $Py -u 'study_2027\novelty_suite\run_novelty.py' --root data --out $Dir 2>&1 | Tee-Object -FilePath (Join-Path $Dir 'run.log')
if ($LASTEXITCODE -ne 0) { throw 'Experiment failed. See run.log' }
$Zip = Join-Path $env:USERPROFILE 'Downloads\MUUFL_Novelty_Both_Results.zip'
Compress-Archive -Path "$Dir\*" -DestinationPath $Zip -Force
Write-Host "COMPLETE. Results ZIP: $Zip"
