@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
".\build_venv\python.exe" -s -B -X utf8 -u tools\benchmark.py %*
set "rc=%errorlevel%"
if not defined IRODORI_NO_PAUSE pause
exit /b %rc%
