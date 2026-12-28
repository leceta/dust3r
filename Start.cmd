@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run setup.ps1 before starting the application.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" server.py
if errorlevel 1 pause
