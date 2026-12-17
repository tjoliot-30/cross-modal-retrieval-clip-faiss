# Windows equivalent of run.sh:   .\run.ps1   or   .\run.ps1 --quick
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONPATH = "$PSScriptRoot\src"
python scripts/download_data.py
python -m cmr.run_all @args
if ($args -notcontains "--quick") {
  python -m cmr.failures
  python -m cmr.failures --render
  python -m cmr.make_figures
}
Write-Host "Done. See results/ and figures/."
