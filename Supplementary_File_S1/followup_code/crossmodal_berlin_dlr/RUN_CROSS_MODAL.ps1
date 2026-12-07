$ErrorActionPreference = 'Stop'
$Project = (Get-Location).Path
$Root = Join-Path $Project 'cross_modal\run.py'
if (-not (Test-Path $Root)) { throw "Cannot find $Root. Run from the PGPL project root." }
python -c "import numpy, scipy, tifffile, torch; print(1)"
if ($LASTEXITCODE -ne 0) { throw 'Dependencies missing. Run python -m pip install numpy scipy tifffile torch.' }
python $Root --project $Project --dataset all --validate-only
if ($LASTEXITCODE -ne 0) { throw 'Validation failed. No experiments started.' }
try {
  python $Root --project $Project --dataset all
  if ($LASTEXITCODE -ne 0) { throw 'Training failed. Inspect output under study_2027\cross_modal\results.' }
  python .\cross_modal\summarize.py (Join-Path $Project 'study_2027\cross_modal\results')
} finally {
  $Out = Join-Path $Project 'study_2027\cross_modal\results'
  $Dest = Join-Path $env:USERPROFILE 'Downloads\CrossModal_Results.zip'
  if (Test-Path $Out) {
    if (Test-Path $Dest) { Remove-Item $Dest -Force }
    Compress-Archive -Path "$Out\*" -DestinationPath $Dest -CompressionLevel Optimal
    Write-Host "Results package: $Dest"
  }
}
