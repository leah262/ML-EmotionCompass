@echo off
title ML-EmotionCompass - Frontend
cd /d "%~dp0"

REM Prefer an existing shell token; otherwise load ../local.env for local runs.
if "%VITE_API_TOKEN%"=="" (
    if exist "..\local.env" (
        for /f "usebackq tokens=1,* delims==" %%A in ("..\local.env") do (
            if /I "%%A"=="VITE_API_TOKEN" set "VITE_API_TOKEN=%%B"
        )
    )
)

if "%VITE_API_TOKEN%"=="" (
    echo ERROR: Set VITE_API_TOKEN or create local.env in the repo root.
    echo It must match backend API_AUTH_TOKEN exactly.
    pause
    exit /b 1
)

if not exist "node_modules\vite\bin\vite.js" (
    echo Installing npm packages...
    call npm install
)

echo Starting frontend - check terminal for URL (usually http://localhost:5173)
echo Token loaded for API auth ^(must match backend^).
call npm run dev
pause
