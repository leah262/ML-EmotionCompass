@echo off
echo ML-EmotionCompass Setup
echo ======================
cd /d "%~dp0backend"

if not exist "venv\Scripts\python.exe" (
    echo Creating Python venv...
    py -3.10 -m venv venv
)

echo Installing Python packages (may take several minutes)...
venv\Scripts\python.exe -m pip install --upgrade pip --trusted-host pypi.org --trusted-host files.pythonhosted.org
venv\Scripts\pip install -r requirements.txt --trusted-host pypi.org --trusted-host files.pythonhosted.org

if not exist "social_model.pth" (
    echo Generating synthetic data and training model...
    venv\Scripts\python.exe generate_synthetic_data.py
    venv\Scripts\python.exe train.py --epochs 5
)

cd ..\frontend
echo Installing frontend packages...
call npm install

echo.
echo Setup complete!
echo 1. Double-click backend\run.bat
echo 2. Double-click frontend\run.bat
pause
