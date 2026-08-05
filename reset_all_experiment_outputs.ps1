param([switch]$Force)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$target = Join-Path $root "outputs"
if (-not (Test-Path $target)) {
    New-Item -ItemType Directory -Force -Path (Join-Path $root "outputs\runs") | Out-Null
    Write-Host "No existing outputs folder. Created outputs\runs."
    exit 0
}

Write-Host "This will permanently delete every previous experiment result under:"
Write-Host "  $target"
Write-Host "Including split001-split007, ablation, robustness, raw calls, errors, metrics, and console logs."

if (-not $Force) {
    $answer = Read-Host "Type DELETE ALL RESULTS to continue"
    if ($answer -ne "DELETE ALL RESULTS") {
        Write-Host "Cancelled."
        exit 1
    }
}

Remove-Item $target -Recurse -Force
New-Item -ItemType Directory -Force -Path (Join-Path $root "outputs\runs") | Out-Null
Write-Host "All old experiment outputs were deleted. Fresh outputs\runs created."
