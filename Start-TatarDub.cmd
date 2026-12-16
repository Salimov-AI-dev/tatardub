@echo off
setlocal
cd /d "%~dp0"
if not exist "prototype\.venv\Scripts\python.exe" goto missing
if not exist "prototype\ui\dist\index.html" goto missing
"prototype\.venv\Scripts\python.exe" -X utf8 "prototype\launch.py"
if errorlevel 1 pause
exit /b
:missing
echo TatarDub requires local setup. See docs\LOCAL_PROTOTYPE.md
pause
exit /b 1
