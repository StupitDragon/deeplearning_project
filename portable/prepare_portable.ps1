$ErrorActionPreference = "Stop"
$repo = Split-Path $PSScriptRoot -Parent
$bundle = Join-Path $PSScriptRoot "bundle"
if (Test-Path $bundle) {
    $r = (Resolve-Path -LiteralPath $bundle).Path
    $p = (Resolve-Path -LiteralPath $PSScriptRoot).Path
    if (-not $r.StartsWith($p + [IO.Path]::DirectorySeparatorChar)) { throw "refusing $r" }
    Remove-Item -LiteralPath $r -Recurse -Force
}
$dirs = @("code\papers\ZS-HPD", "code\tools", "code\platform", "portable", "data", "noise\gaussian_s50", "noise\poisson")
foreach ($d in $dirs) { New-Item -ItemType Directory -Force -Path (Join-Path $bundle $d) | Out-Null }

Copy-Item -LiteralPath (Join-Path $repo "papers\ZS-HPD\upstream") -Destination (Join-Path $bundle "code\papers\ZS-HPD\upstream") -Recurse
Copy-Item -LiteralPath (Join-Path $repo "papers\ZS-HPD\reproduction") -Destination (Join-Path $bundle "code\papers\ZS-HPD\reproduction") -Recurse
Copy-Item -LiteralPath (Join-Path $repo "platform") -Destination (Join-Path $bundle "code\platform") -Recurse
New-Item -ItemType Directory -Force -Path (Join-Path $bundle "code\tools") | Out-Null
Copy-Item -LiteralPath (Join-Path $repo "tools\run_consensus_full.py") -Destination (Join-Path $bundle "code\tools\run_consensus_full.py")
New-Item -ItemType Directory -Force -Path (Join-Path $bundle "code\papers\ZS-HPD\experiments\zs-hpd-20261130-161805-99ef") | Out-Null
Copy-Item -LiteralPath (Join-Path $repo "papers\ZS-HPD\experiments\zs-hpd-20261130-161805-99ef\config.json") -Destination (Join-Path $bundle "code\papers\ZS-HPD\experiments\zs-hpd-20261130-161805-99ef\config.json")
Copy-Item -LiteralPath (Join-Path $repo "requirements.txt") -Destination (Join-Path $bundle "code\requirements.txt")

foreach ($f in @("README.md", "expected.json", "preflight.py", "run_poisson_portable.py", "run_gaussian.ps1", "run_poisson.ps1", "run_smoke.ps1", "collect_results.ps1")) {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $f) -Destination (Join-Path $bundle "portable\$f")
}
Copy-Item -Path (Join-Path $repo "papers\ZS-HPD\datasets\kodak24\*.png") -Destination (Join-Path $bundle "data\kodak24") -Force
Copy-Item -LiteralPath (Join-Path $repo "papers\ZS-HPD\reports\_consensus_s50\noise_cache") -Destination (Join-Path $bundle "noise\gaussian_s50\noise_cache") -Recurse
foreach ($lam in @(50, 25, 10)) {
    $src = Join-Path $repo "deliverables\combo-innovations-2026-12-13\run\lam${lam}_sameinput\meta"
    $dst = Join-Path $bundle "noise\poisson\lam$lam\meta"
    New-Item -ItemType Directory -Force -Path $dst | Out-Null
    Copy-Item -Path (Join-Path $src "*") -Destination $dst -Force
}
$size = (Get-ChildItem -LiteralPath $bundle -Recurse -File | Measure-Object Length -Sum).Sum
Write-Host ("bundle: {0}" -f $bundle)
Write-Host ("size: {0:N1} MB" -f ($size / 1MB))
Write-Host "next: copy this bundle to the other laptop, then run portable\preflight.py"
