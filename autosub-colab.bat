@echo off
setlocal
set "ROOT=%~dp0"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"

if exist "%ROOT%.venv\Scripts\python.exe" (
    "%ROOT%.venv\Scripts\python.exe" "%ROOT%main.py" %*
) else (
    python "%ROOT%main.py" %*
)
endlocal
