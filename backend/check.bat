@echo off
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo ERROR: venv not found. Run ..\setup.bat first.
    pause
    exit /b 1
)

echo.
echo [1] venv Python (use this one):
venv\Scripts\python.exe -c "import sys; print('   ', sys.executable)"
venv\Scripts\python.exe -c "import torch, fastapi; print('   OK - torch + fastapi installed')"

echo.
echo [2] plain "python" on PATH (often WRONG on this machine):
where python 2>nul
python -c "import sys; print('   ', sys.executable)" 2>nul
python -c "import torch" 2>nul && echo    OK || echo    MISSING torch - do NOT use plain python

echo.
echo Run backend with:  run.bat
echo Or:                 venv\Scripts\python.exe main.py
echo Do NOT use:         python main.py
echo.
pause
