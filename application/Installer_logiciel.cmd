@echo off
setlocal
cd /d "%~dp0"
set "PYTHONDONTWRITEBYTECODE=1"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "PIP_CACHE_DIR=%~dp0.cache\pip"
echo Installation locale dans application\.venv uniquement.
if not exist ".venv\Scripts\python.exe" (
    python -B -m venv --system-site-packages ".venv"
    if errorlevel 1 goto :failed
)
".venv\Scripts\python.exe" -B -m pip install -r requirements.txt
if errorlevel 1 goto :failed
".venv\Scripts\python.exe" -B -m pip install -r requirements-cpu.txt
if errorlevel 1 goto :failed
echo.
echo Installation terminee. Ouvre Lancer_logiciel.cmd.
pause
exit /b 0
:failed
echo.
echo Installation interrompue. Verifie Python et la connexion Internet.
pause
exit /b 1
