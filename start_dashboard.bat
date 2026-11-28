@echo off
setlocal
cd /d "%~dp0"
python -m cluedo_rl dashboard
if errorlevel 1 pause
