param([switch]$Force)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root
$targets = @("outputs\\runs", "outputs\\sufficiency_repeatability", "outputs\\neutral_agent_ablation")
$existing = $targets | Where-Object { Test-Path $_ }
if ($existing.Count -eq 0) { Write-Host "No existing experiment outputs found."; exit 0 }
Write-Host "The following experiment output folders will be permanently deleted:"
$existing | ForEach-Object { Write-Host "  $_" }
if (-not $Force) {
  $answer = Read-Host "Type DELETE to continue"
  if ($answer -ne "DELETE") { Write-Host "Cancelled."; exit 1 }
}
foreach ($target in $existing) { Remove-Item $target -Recurse -Force }
New-Item -ItemType Directory -Force -Path "outputs\\runs" | Out-Null
Write-Host "Old experiment outputs deleted. Fresh run directory created."
