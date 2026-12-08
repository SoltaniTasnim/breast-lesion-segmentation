@echo off
setlocal
cd /d "%~dp0"
set "PYTHONDONTWRITEBYTECODE=1"
if not exist ".venv\Scripts\python.exe" goto :install
".venv\Scripts\python.exe" -B -c "import torch, torchvision, streamlit, plotly, pandas" >nul 2>&1
if errorlevel 1 goto :install
".venv\Scripts\python.exe" -B -c "import urllib.request; r=urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health',timeout=2); assert r.read().strip()==b'ok'" >nul 2>&1
if not errorlevel 1 (
    start "" "http://127.0.0.1:8501"
    exit /b 0
)
echo Le logiciel va s'ouvrir dans ton navigateur.
echo Garde cette fenetre ouverte pendant la demonstration.
echo Adresse : http://127.0.0.1:8501
".venv\Scripts\python.exe" -B -m streamlit run app.py
if errorlevel 1 pause
exit /b
:install
echo Installation necessaire. Ouvre Installer_logiciel.cmd, puis relance ce fichier.
pause
exit /b 1
