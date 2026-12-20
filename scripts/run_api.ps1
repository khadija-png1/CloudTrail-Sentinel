$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot
if (Test-Path ".venv\Scripts\Activate.ps1") { .\.venv\Scripts\Activate.ps1 }
python -m uvicorn src.cloudtrail_sentinel.api.main:app --host 127.0.0.1 --port 8000 --reload