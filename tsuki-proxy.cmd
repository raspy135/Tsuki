@echo off
setlocal
cd /d "%~dp0"
python -m tsuki proxy --listen 0.0.0.0:8001 --upstream http://127.0.0.1:8000 --log-dir data\waking_logs %*
