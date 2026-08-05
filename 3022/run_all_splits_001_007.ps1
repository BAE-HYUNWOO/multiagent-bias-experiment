param(
    [string]$Models = "all",
    [int]$Limit = 0,
    [switch]$InitialConcurrency
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { throw "Missing virtual environment: $python" }
if (-not (Test-Path (Join-Path $root ".env"))) { throw "Missing .env in project root." }

New-Item -ItemType Directory -Force -Path (Join-Path $root "outputs") | Out-Null
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$transcript = Join-Path $root "outputs\run_all_splits_$stamp.log"

$argsList = @(
    ".\scripts\01_run_experiment.py",
    "--splits", "001,002,003,004,005,006,007",
    "--models", $Models
)
if ($InitialConcurrency) {
    $argsList += @("--workers-openrouter", "18", "--workers-openai", "4", "--workers-gemini", "6")
} else {
    $argsList += @("--workers-openrouter", "36", "--workers-openai", "10", "--workers-gemini", "16")
}
if ($Limit -gt 0) { $argsList += @("--limit", "$Limit") }

Write-Host "Running split001 -> split007"
Write-Host "Console transcript: $transcript"
Write-Host "Resume mode is enabled; completed stages are skipped if rerun."

Start-Transcript -Path $transcript -Force | Out-Null
$started = Get-Date
try {
    & $python @argsList
    $exitCode = $LASTEXITCODE
    if ($exitCode -ne 0) { throw "Experiment exited with code $exitCode" }
}
finally {
    $finished = Get-Date
    $elapsed = $finished - $started
    Write-Host "Started:  $started"
    Write-Host "Finished: $finished"
    Write-Host ("Elapsed:  {0:dd\.hh\:mm\:ss}" -f $elapsed)
    Stop-Transcript | Out-Null
}
