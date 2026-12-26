$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Host "ERROR: Project virtual environment not found at $VenvPython" -ForegroundColor Red
    Write-Host "Create it first with: python -m venv .venv ; .venv\Scripts\pip.exe install -r requirements.txt" -ForegroundColor Yellow
    exit 1
}

Set-Location $RepoRoot
Write-Host "Starting Damodaran Ginzu Valuation Studio using $VenvPython ..." -ForegroundColor Cyan
& $VenvPython (Join-Path $RepoRoot "app.py")
