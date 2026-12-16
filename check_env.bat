@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
".\build_venv\python.exe" -s -X utf8 tools\check_environment.py
set "rc=%errorlevel%"
if not defined IRODORI_NO_PAUSE if "%~1"=="" pause
exit /b %rc%
