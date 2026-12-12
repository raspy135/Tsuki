@echo off
setlocal
cd /d "%~dp0"
rem Settings (address, port, model server, dream time) come from tsuki.env; see tsuki.env.example.
python -m tsuki proxy %*
