@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONNOUSERSITE=1"
set IRODORI_BAT=1
:launch
echo 正在启动 Irodori-TTS-v5-Small API ...
".\build_venv\python.exe" -B -s -u -X utf8 api-irodori.py --codec-device cpu %*
set "status=%errorlevel%"
if "%status%"=="75" goto launch
echo 服务已停止。
if not defined IRODORI_NO_PAUSE pause
exit /b %status%

