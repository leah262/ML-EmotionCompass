@echo off
setlocal
echo ML-EmotionCompass Setup
echo ======================
cd /d "%~dp0"

if not exist "local.env" (
    echo Generating a private local API token...
    for /f "usebackq delims=" %%T in (`powershell -NoProfile -Command "[Convert]::ToHexString([Security.Cryptography.RandomNumberGenerator]::GetBytes(32))"`) do set "LOCAL_TOKEN=%%T"
    >"local.env" echo API_AUTH_TOKEN=%LOCAL_TOKEN%
    >>"local.env" echo VITE_API_TOKEN=%LOCAL_TOKEN%
)

cd backend

if not exist "venv\Scripts\python.exe" (
    echo Creating Python venv...
    py -3.10 -m venv venv
)

echo Installing pinned Python packages...
venv\Scripts\python.exe -m pip install --upgrade pip
venv\Scripts\python.exe -m pip install -r requirements-train.txt
venv\Scripts\python.exe download_face_model.py

cd ..\frontend
echo Installing frontend packages...
call npm install

echo.
echo Setup complete!
echo Extract: backend\venv\Scripts\python.exe backend\extract_ravdess.py --db DB
echo Train:   backend\venv\Scripts\python.exe backend\train.py
echo Start:   backend\run.bat   and   frontend\run.bat
echo ^(local.env already shares the API token between both sides^)
pause
