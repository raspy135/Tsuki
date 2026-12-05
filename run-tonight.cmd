@echo off
setlocal
cd /d "%~dp0"

set "VENV_PY=C:\Users\raspb\git\smalltide\experiments\loop_study\venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
    echo [tsuki] ERROR: PyTorch training venv not found at %VENV_PY%
    exit /b 1
)

if not exist "reports" mkdir "reports"
for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyy-MM-dd_HHmmss"') do set "STAMP=%%i"
set "LOGFILE=reports\sleep_%STAMP%.log"

set "PYTHONPATH=%~dp0"
set "PYTHONUNBUFFERED=1"

echo [tsuki] Starting overnight sleep cycle (%STAMP%)
echo [tsuki] Logging to %LOGFILE%
powershell -NoProfile -Command "& '%VENV_PY%' -m tsuki sleep --config configs\inkling2_smalltide.toml %* 2>&1 | Tee-Object -FilePath '%LOGFILE%'; exit $LASTEXITCODE"
set "RC=%ERRORLEVEL%"
echo [tsuki] Sleep cycle exited with code %RC%. See %LOGFILE% and reports\
exit /b %RC%
