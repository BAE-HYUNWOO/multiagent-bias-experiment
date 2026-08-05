param(
    [string]$Splits = "002,003,004,005,006,007",
    [string]$Models = "all",
    [int]$Limit = 0
)
$ErrorActionPreference = "Stop"
$argsList = @(
    ".\scripts\01_run_experiment.py",
    "--splits", $Splits,
    "--models", $Models,
    "--workers-openrouter", "18",
    "--workers-openai", "4",
    "--workers-gemini", "6"
)
if ($Limit -gt 0) { $argsList += @("--limit", "$Limit") }
& .\.venv\Scripts\python.exe @argsList
exit $LASTEXITCODE
