# Start InkClone with the project's virtual environment.
#   .\run.ps1          -> http://127.0.0.1:8000 (API + built UI)
#   .\run.ps1 -Dev     -> also starts the Vite dev server on http://localhost:5173
param([switch]$Dev)

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $root "venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Error "venv not found. Create it: python -m venv venv; venv\Scripts\pip install -r backend\requirements.txt -r backend\requirements-ocr.txt"
    exit 1
}

if ($Dev) {
    Start-Process -WorkingDirectory (Join-Path $root "frontend") -FilePath "npm.cmd" -ArgumentList "run", "dev"
}

& $python -m uvicorn app.main:app --app-dir (Join-Path $root "backend") --host 127.0.0.1 --port 8000
