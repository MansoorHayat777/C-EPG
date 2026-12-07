$ErrorActionPreference = 'Stop'
$Project = (Get-Location).Path
$Output = Join-Path $Project 'study_2027\remaining_experiments\results'
$Zip = Join-Path $env:USERPROFILE 'Downloads\Study2027_Remaining_Experiments_Results.zip'
$Nyu = Join-Path $Project 'data\_incoming\NYUv2_RGBD\nyu_depth_v2_labeled.mat'

function Check-LastExit([string]$Label) {
    if ($LASTEXITCODE -ne 0) { throw "$Label failed with exit code $LASTEXITCODE" }
}
function Package-Results {
    $existing = Test-Path $Output
    if ($existing) {
        $Parent = Split-Path $Output -Parent
        $Temp = Join-Path $env:TEMP 'Study2027_Remaining_Experiments_Export'
        if (Test-Path $Temp) { Remove-Item $Temp -Recurse -Force }
        New-Item -ItemType Directory -Force -Path $Temp | Out-Null
        Copy-Item $Output (Join-Path $Temp 'results') -Recurse -Force
        Copy-Item (Join-Path $Project 'REMAINING_EXPERIMENTS_README.md') (Join-Path $Temp 'README.md') -Force
        if (Test-Path $Zip) { Remove-Item $Zip -Force }
        Compress-Archive -Path (Join-Path $Temp '*') -DestinationPath $Zip -CompressionLevel Optimal
        Write-Host "Results saved: $Zip"
    } else {
        Write-Warning 'No result directory yet, no result ZIP to package.'
    }
}

try {
    Write-Host '========== Dependencies =========='
    python -m pip install --disable-pip-version-check -q numpy scipy h5py huggingface_hub
    Check-LastExit 'Dependency installation'
    python -m study_additional.deps_check
    Check-LastExit 'Torch check'

    Write-Host '========== Package self-test =========='
    python -m study_additional.self_test
    Check-LastExit 'Self-test'

    Write-Host '========== Berlin HSI-SAR validation =========='
    python -m study_additional.run --project "$Project" --dataset BerlinHSISAR --validate-only
    Check-LastExit 'Berlin validation'

    Write-Host '========== NYUv2 labelled RGB-D download / verification =========='
    python -m study_additional.download_nyu --project "$Project"
    Check-LastExit 'NYUv2 download and HDF5 verification'
    python -m study_additional.run --project "$Project" --dataset NYUv2_RGBD --validate-only
    Check-LastExit 'NYUv2 validation'

    Write-Host '========== Independent FixMatch-style framework: Berlin =========='
    python -u -m study_additional.run --project "$Project" --dataset BerlinHSISAR
    Check-LastExit 'Berlin experiments'

    Write-Host '========== Independent FixMatch-style framework: NYUv2 RGB-D =========='
    python -u -m study_additional.run --project "$Project" --dataset NYUv2_RGBD
    Check-LastExit 'NYUv2 experiments'
    Write-Host 'All planned experiments completed.'
}
finally {
    Package-Results
}
