# CardioSight Backend Startup Script
$ErrorActionPreference = "Stop"

Write-Host "CardioSight Backend Server" -ForegroundColor Cyan
Set-Location -Path (Join-Path $PSScriptRoot "backend")

$python = Join-Path (Get-Location).Path "venv\Scripts\python.exe"
if (!(Test-Path $python)) {
    Write-Error "Backend virtual environment not found. Review the approved setup instructions; this script does not install packages."
    exit 1
}

& $python -c "import fastapi, sqlalchemy, jose, passlib, email_validator, pydantic_settings, multipart, bcrypt, pytz"
if ($LASTEXITCODE -ne 0) {
    Write-Error "Required backend packages are missing. This script does not install packages."
    exit 1
}

& $python -m app.init_db
if ($LASTEXITCODE -ne 0) {
    Write-Error "Database initialization failed."
    exit $LASTEXITCODE
}

Write-Host "Backend: http://localhost:8000" -ForegroundColor Cyan
Write-Host "Model checkpoints run on demand in their existing isolated environments." -ForegroundColor Cyan
Write-Host "Create the first Super Admin with: python -m app.create_super_admin --email <email>" -ForegroundColor Yellow
Write-Host "Auto-reload is disabled so Windows can run asynchronous model subprocesses." -ForegroundColor Yellow
& $python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
