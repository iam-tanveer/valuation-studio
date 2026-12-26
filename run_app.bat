@echo off
setlocal
set "REPO_ROOT=%~dp0"
set "VENV_PY=%REPO_ROOT%.venv\Scripts\python.exe"

if not exist "%VENV_PY%" (
    echo ERROR: Project virtual environment not found at "%VENV_PY%"
    echo Create it first with: python -m venv .venv ^&^& .venv\Scripts\pip.exe install -r requirements.txt
    pause
    exit /b 1
)

cd /d "%REPO_ROOT%"
echo Starting Damodaran Ginzu Valuation Studio using "%VENV_PY%" ...
"%VENV_PY%" "%REPO_ROOT%app.py"
