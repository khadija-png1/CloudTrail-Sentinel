$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $repoRoot
if (Test-Path ".venv\Scripts\Activate.ps1") { .\.venv\Scripts\Activate.ps1 }
python -m streamlit run src/cloudtrail_sentinel/ui/app.py --server.address 127.0.0.1 --server.port 8501