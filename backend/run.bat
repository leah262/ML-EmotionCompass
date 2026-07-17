@echo off
title ML-EmotionCompass - Backend
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo ERROR: venv not found. Run setup first:
    echo   py -3.10 -m venv venv
    echo   venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

REM Prefer an existing shell token; otherwise load ../local.env for local runs.
if "%API_AUTH_TOKEN%"=="" (
    if exist "..\local.env" (
        for /f "usebackq tokens=1,* delims==" %%A in ("..\local.env") do (
            if /I "%%A"=="API_AUTH_TOKEN" set "API_AUTH_TOKEN=%%B"
        )
    )
)

if "%API_AUTH_TOKEN%"=="" (
    echo ERROR: Set API_AUTH_TOKEN or create local.env in the repo root.
    pause
    exit /b 1
)

echo Starting authenticated backend on http://localhost:8000
echo Using the same token as frontend VITE_API_TOKEN / local.env
echo.
venv\Scripts\python.exe main.py
pause
