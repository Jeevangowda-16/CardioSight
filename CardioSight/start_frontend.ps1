# CardioSight Frontend Startup Script
$ErrorActionPreference = "Stop"

Write-Host "CardioSight Frontend Development Server" -ForegroundColor Cyan
Set-Location -Path (Join-Path $PSScriptRoot "frontend")

if (!(Test-Path "node_modules")) {
    Write-Error "Frontend dependencies are not installed. This script does not install packages; request approval before installing them."
    exit 1
}

Write-Host "Frontend: http://localhost:5173" -ForegroundColor Cyan
npm run dev
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
