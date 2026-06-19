@echo off
cd /d "%~dp0"
echo Using venv Python:
venv\Scripts\python.exe -c "import torch, fastapi; print('OK - ready to run')"
pause
