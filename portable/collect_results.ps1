$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$stamp = Get-Date -Format "yyyyMMdd-HHmm"
$dest = Join-Path $root "results_$env:COMPUTERNAME-$stamp.zip"
$runs = Join-Path $root "runs"
if (-not (Test-Path $runs)) { throw "no runs directory: $runs" }
Compress-Archive -Path (Join-Path $runs "*") -DestinationPath $dest -Force
Write-Host "wrote $dest"
Write-Host "请只回传这个 zip，不要覆盖原机器的 papers/ reports/ 或 members/。"
