@echo off
title ML-EmotionCompass - Backend
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo ERROR: venv not found. Run setup first:
    echo   py -3.10 -m venv venv
    echo   venv\Scripts\pip install -r requirements.txt --trusted-host pypi.org --trusted-host files.pythonhosted.org
    pause
    exit /b 1
)

echo Starting backend on http://localhost:8000
echo Docs: http://localhost:8000/docs
echo.
venv\Scripts\python.exe main.py
pause
