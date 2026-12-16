$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$out = Join-Path $root "runs\smoke_gaussian"
New-Item -ItemType Directory -Force -Path $out | Out-Null
$cache = Join-Path $root "noise\gaussian_s50\noise_cache"
if (-not (Test-Path $cache)) { throw "missing noise cache: $cache" }
$dst = Join-Path $out "noise_cache"
if (Test-Path $dst) { Remove-Item -LiteralPath $dst -Recurse -Force }
Copy-Item -LiteralPath $cache -Destination $dst -Recurse
Write-Host "`n=== Gaussian smoke: kodim01 seed1234, expected 24.7086 +/- 0.10 ==="
python "$root\code\tools\run_consensus_full.py" --seeds 1234 --limit 1 --level 50 --reuse --data "$root\data\kodak24" --out $out
Write-Host "`n=== Poisson smoke: lam50 kodim01 s0 split, expected 28.3859 +/- 0.10 ==="
python "$root\portable\run_poisson_portable.py" --lams 50 --runs 0 --limit 1
