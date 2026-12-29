@echo off
setlocal
cd /d "%~dp0"
where py.exe >nul 2>nul
if errorlevel 1 (
    python -X utf8 monitor.py --host 127.0.0.1 --port 8080 --open-browser
) else (
    py -3 -X utf8 monitor.py --host 127.0.0.1 --port 8080 --open-browser
)
if errorlevel 1 (
    echo Check Python 3.10+ and port 8080. See README.md for help.
    pause
)
