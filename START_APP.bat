@echo off
title EstateIQ - House Price Prediction System
cd /d "%~dp0"
echo ==============================================================
echo    EstateIQ - House Price Prediction System
echo ==============================================================
echo.
where python >nul 2>nul
if errorlevel 1 (
  echo Python was not found. Install Python 3.10+ from python.org and tick
  echo "Add python.exe to PATH", then run this file again.
  pause
  exit /b 1
)
echo [1/3] Checking libraries (first run can take a few minutes)...
python -m pip install -q --disable-pip-version-check -r requirements.txt
if errorlevel 1 (
  echo Library installation failed. Check your internet connection and try again.
  pause
  exit /b 1
)
echo [2/3] Starting the REST API on http://127.0.0.1:8000  (docs: /docs)
start "EstateIQ API" /min python -m uvicorn api:app --host 127.0.0.1 --port 8000
echo [3/3] Starting the web app on http://localhost:8501
echo.
echo The app opens in your browser. Keep this window open while you use it.
echo Close this window (and the minimised "EstateIQ API" window) to stop.
echo.
python -m streamlit run app.py --server.port 8501 --server.headless false
pause
