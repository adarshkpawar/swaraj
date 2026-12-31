@echo off
cd /d "%~dp0"
if exist Swaraj.exe (start "" Swaraj.exe & exit /b)
if exist .venv\Scripts\pythonw.exe (start "" .venv\Scripts\pythonw.exe run.py & exit /b)
echo Swaraj is not set up yet. Run setup.ps1 first.
pause
