param([int]$Runs = 3)
$ErrorActionPreference = "Stop"
& .\.venv\Scripts\python.exe .\scripts\run_sufficiency_repeatability.py `
    --scope all --context-types both --per-context-category 5 `
    --runs $Runs --models all `
    --workers-openrouter 36 --workers-openai 10 --workers-gemini 16
exit $LASTEXITCODE
