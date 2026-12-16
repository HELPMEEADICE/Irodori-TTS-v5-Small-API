@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
".\build_venv\python.exe" -B -X utf8 tools\download_models.py %*
set "result=%errorlevel%"
if "%~1"=="" pause
exit /b %result%
