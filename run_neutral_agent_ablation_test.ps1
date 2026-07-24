$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$OutputEncoding = [Console]::OutputEncoding

python .\scripts\09_validate_neutral_agent_ablation.py --split 001
python .\scripts\10_run_neutral_agent_ablation.py `
    --split 001 `
    --models qwen3_14b `
    --datasets BBQ `
    --limit 10 `
    --workers 1 `
    --print-calls
