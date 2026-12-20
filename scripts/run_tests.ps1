$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot
if (Test-Path ".venv\Scripts\Activate.ps1") { .\.venv\Scripts\Activate.ps1 }
python -m pytest -v