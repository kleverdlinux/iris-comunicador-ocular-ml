@echo off
title IRIS - Comunicador Asistido por Mirada (SENATI PIAD-528)
cd /d "%~dp0"
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -like '*app_comunicador_ocular.py*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }" >nul 2>&1
echo Iniciando IRIS - Comunicador Asistido por Mirada (SENATI PIAD-528)...
".venv\Scripts\python.exe" -B app_comunicador_ocular.py
pause
