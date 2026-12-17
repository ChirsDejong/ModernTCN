@echo off
if not exist "%~dp0wifi_qoe\results\briefing.html" (
  echo Briefing not found. See wifi_qoe\LAUNCH.md.
  pause
  exit /b 1
)
start "" "%~dp0wifi_qoe\results\briefing.html"
