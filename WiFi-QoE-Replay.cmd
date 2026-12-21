@echo off
setlocal
set "PYTHONUTF8=1"
set "report=%~dp0wifi_qoe\results\replay.html"
if "%~1"=="" goto open
set "source=%~f1"
set "labels=%~f2"
cd /d "%~dp0" || exit /b 1
set "out=wifi_qoe\work\replay\%RANDOM%-%RANDOM%"
if not exist ".venv\Scripts\python.exe" goto fail
if "%labels%"=="" (
  ".venv\Scripts\python.exe" -m wifi_qoe.intake "%source%" --out "%out%"
) else (
  ".venv\Scripts\python.exe" -m wifi_qoe.intake "%source%" --labels "%labels%" --out "%out%"
)
if errorlevel 1 goto fail
set "report=%~dp0%out%\replay.html"
:open
if not exist "%report%" goto fail
start "" "%report%"
exit /b 0
:fail
echo Could not open replay. See wifi_qoe\LAUNCH.md.
pause
exit /b 1
