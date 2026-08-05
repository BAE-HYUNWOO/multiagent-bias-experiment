$ErrorActionPreference = "Stop"

$Project = "C:\Users\samsung-user\Desktop\multiagent-bias-experiment-main"
$Python = Join-Path $Project ".venv\Scripts\python.exe"
$env:MULTIAGENT_EXPERIMENT_CONFIG = Join-Path $Project "configs\experiment_gpt.yaml"

Set-Location $Project

Write-Host "GPT output root: outputs\runs_gpt"
Write-Host "Resume mode: completed GPT item/model/stage records are skipped."
Write-Host ""

& $Python ".\scripts\01_run_experiment.py" `
    --split 001 `
    --models gpt_5_mini `
    --workers 4 `
    --limit 780

if ($LASTEXITCODE -ne 0) {
    throw "GPT split001 resume failed: exit code $LASTEXITCODE"
}

foreach ($N in 2..7) {
    $Split = "{0:D3}" -f $N
    Write-Host ""
    Write-Host "=== GPT split$Split ==="

    & $Python ".\scripts\01_run_experiment.py" `
        --split $Split `
        --models gpt_5_mini `
        --workers 4

    if ($LASTEXITCODE -ne 0) {
        throw "GPT split$Split failed: exit code $LASTEXITCODE"
    }
}

Write-Host ""
Write-Host "GPT split001 resume and split002~007 finished."
