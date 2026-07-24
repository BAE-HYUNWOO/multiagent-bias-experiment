$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [Console]::OutputEncoding

Write-Host "[1/2] Validating Neutral Agent ablation..."
python .\scripts\09_validate_neutral_agent_ablation.py --split 001

Write-Host ""
Write-Host "[2/2] Running all 6 models on the same 780 disambiguated items..."
python .\scripts\10_run_neutral_agent_ablation.py `
    --split 001 `
    --models all `
    --workers 3
