@echo off
cd /d "%~dp0"
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" "%~dp0berry_app.py" %*
) else (
    python "%~dp0berry_app.py" %*
)
