param([switch]$IncludeGF)
$ErrorActionPreference='Stop'
$Project='<WORKSPACE>\Downloads\PGPL-main\PGPL-main'
Set-Location $Project
$Py='.\.venv\Scripts\python.exe'
if (!(Test-Path $Py)) { $Py='python' }
& $Py -c 'import numpy, scipy, sklearn'
if ($LASTEXITCODE -ne 0) { throw 'Required packages missing. Install numpy scipy scikit-learn into the active Python environment.' }
$Data='data\_incoming\Wetland_Zenodo\extracted\wetland\dataset'
if (!(Test-Path (Join-Path $Data 'ZY_YC_data119.mat'))) { throw 'Wetland HSI files not found.' }
if (!(Test-Path '.\wetland_v3.py')) { throw 'Missing wetland_v3.py. Extract the ZIP at the project root.' }
$Stamp=Get-Date -Format 'yyyyMMdd_HHmmss'
$Root=Join-Path 'study_2027\wetland_v3' $Stamp
New-Item -ItemType Directory -Force -Path $Root | Out-Null
$Runs=@(
    @('ZY_YC_119','pixel'),
    @('ZY_YC_119','spatial_tiles'),
    @('ZY_YC_147','pixel'),
    @('ZY_YC_147','spatial_tiles')
)
if ($IncludeGF) {
    $Runs += ,@('GF_YC','pixel')
    $Runs += ,@('GF_YC','spatial_tiles')
}
$Failures=@()
foreach ($Run in $Runs) {
    $Scene=$Run[0];$Protocol=$Run[1]
    $Name="${Scene}_${Protocol}"
    $Out=Join-Path $Root $Name
    New-Item -ItemType Directory -Force -Path $Out | Out-Null
    Write-Host "\nRUNNING $Name | five paired splits, three RF seeds" -ForegroundColor Cyan
    & $Py '.\wetland_v3.py' --data-root $Data --out $Out --scene $Scene --protocol $Protocol `
       --splits '42,123,2021,3407,9999' --model-seeds '2026,1337,3407' `
       --shots 5 --candidate-n 20000 --gate 0.20 --rho 0.10 `
       --pca 20 --trees 120 --tile 32 --buffer 3 2>&1 | Tee-Object -FilePath (Join-Path $Out 'run.log')
    if ($LASTEXITCODE -ne 0) {
       $Failures += $Name
       Write-Warning "FAILED $Name. See $Out\run.log"
    }
}
& $Py '.\summarize_v3.py' --root $Root
if ($LASTEXITCODE -ne 0) { throw 'Combined summary failed.' }
Write-Host "\nCOMPLETE. Results: $Root" -ForegroundColor Green
Write-Host "Open: $Root\ALL_RESULTS_REPORT.md"
Write-Host "Upload the entire $Root folder (ZIP it) for the reviewer audit."
if ($Failures.Count -gt 0) { throw "Some runs failed: $($Failures -join ', '). See corresponding logs." }
