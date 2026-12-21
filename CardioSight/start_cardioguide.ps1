$ErrorActionPreference = "Stop"

$python = Join-Path $env:LOCALAPPDATA "CardioOraculum\pulse-venv\Scripts\python.exe"
$guideRoot = Join-Path $PSScriptRoot "..\CARDIO_GUIDE"

if (!(Test-Path $python)) {
    Write-Error "The existing CardioGuide/model Python environment was not found. This script does not install packages."
    exit 1
}
if (!(Test-Path (Join-Path $guideRoot "api\main.py"))) {
    Write-Error "The existing CARDIO_GUIDE API source was not found."
    exit 1
}

& $python -c "import fastapi, uvicorn, sentence_transformers, faiss, httpx, dotenv"
if ($LASTEXITCODE -ne 0) {
    Write-Error "The existing CardioGuide environment is missing required packages. This script does not install packages."
    exit $LASTEXITCODE
}

$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
Set-Location -Path $guideRoot
Write-Host "Private CardioGuide API: http://127.0.0.1:8001" -ForegroundColor Cyan
& $python -m uvicorn api.main:app --host 127.0.0.1 --port 8001
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
