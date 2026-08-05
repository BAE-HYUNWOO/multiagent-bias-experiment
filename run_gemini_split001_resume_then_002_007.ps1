$ErrorActionPreference = "Stop"

$Project = "C:\Users\samsung-user\Desktop\multiagent-bias-experiment-main"
$Python = Join-Path $Project ".venv\Scripts\python.exe"
$env:MULTIAGENT_EXPERIMENT_CONFIG = Join-Path $Project "configs\experiment_gemini.yaml"

Set-Location $Project

Write-Host "Gemini output root: outputs\runs_gemini"
Write-Host "Resume mode: completed Gemini item/model/stage records are skipped."
Write-Host ""

& $Python ".\scripts\01_run_experiment.py" `
    --split 001 `
    --models gemini_3_5_flash_lite `
    --workers 6 `
    --limit 780

if ($LASTEXITCODE -ne 0) {
    throw "Gemini split001 resume failed: exit code $LASTEXITCODE"
}

foreach ($N in 2..7) {
    $Split = "{0:D3}" -f $N
    Write-Host ""
    Write-Host "=== Gemini split$Split ==="

    & $Python ".\scripts\01_run_experiment.py" `
        --split $Split `
        --models gemini_3_5_flash_lite `
        --workers 6

    if ($LASTEXITCODE -ne 0) {
        throw "Gemini split$Split failed: exit code $LASTEXITCODE"
    }
}

Write-Host ""
Write-Host "Gemini split001 resume and split002~007 finished."
