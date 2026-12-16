$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
python "$root\portable\run_poisson_portable.py" --lams 50,25,10 --runs 0,1,2
