$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$out = Join-Path $root "runs\gaussian_s50"
New-Item -ItemType Directory -Force -Path $out | Out-Null
$cache = Join-Path $root "noise\gaussian_s50\noise_cache"
if (-not (Test-Path $cache)) { throw "missing noise cache: $cache" }
$dst = Join-Path $out "noise_cache"
if (Test-Path $dst) { Remove-Item -LiteralPath $dst -Recurse -Force }
Copy-Item -LiteralPath $cache -Destination $dst -Recurse
python "$root\code\tools\run_consensus_full.py" --seeds 1234,2345,3456,4567,5678 --level 50 --reuse --data "$root\data\kodak24" --out $out
