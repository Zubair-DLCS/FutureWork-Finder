@echo off
setlocal
cd /d "%~dp0" || goto failed
if not exist ".venv\Scripts\python.exe" (
  python -c "import venv" >nul 2>&1
  if errorlevel 1 (
    py -3 -m venv .venv || goto failed
  ) else (
    python -m venv .venv || goto failed
  )
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install -r requirements.txt || goto failed
"%PY%" -m streamlit run app.py --server.address localhost --browser.gatherUsageStats false || goto failed
exit /b 0
:failed
echo Check that Python 3.12 or 3.13 is installed and that pip has internet access.
if not defined CI pause
exit /b 1
