@echo off
setlocal
cd /d "%~dp0" || exit /b 1
title ModernTCN - WiFi QoE
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
  if "%~1"=="" (
    echo No local Python environment. Opening the offline replay with recorded scores.
    call "%~dp0WiFi-QoE-Replay.cmd"
    exit /b
  )
  echo Python environment not found. See wifi_qoe\LAUNCH.md.
  pause
  exit /b 1
)
set "entry=wifi_qoe.live --mock"
if /i "%~1"=="usb" set "entry=wifi_qoe.live --usb"
if /i "%~1"=="label" set "entry=wifi_qoe.annotate"
echo Opening local WiFi QoE panel. Keep this window open while using the page.
if /i "%~1"=="label" if not "%~2"=="" goto single
".venv\Scripts\python.exe" -u -m %entry%
goto result
:single
".venv\Scripts\python.exe" -u -m wifi_qoe.annotate --input "%~2"
:result
if errorlevel 1 (
  echo Could not start the panel. See wifi_qoe\LAUNCH.md.
  pause
  exit /b 1
)
