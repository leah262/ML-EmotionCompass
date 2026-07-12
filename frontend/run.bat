@echo off
title ML-EmotionCompass - Frontend
cd /d "%~dp0"

if not exist "node_modules\vite\bin\vite.js" (
    echo Installing npm packages...
    call npm install
)

echo Starting frontend - check terminal for URL (usually http://localhost:5173)
call npm run dev
pause
