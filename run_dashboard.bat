@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Creating the local Python environment...
  python -m venv .venv
  if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -c "import streamlit, plotly" >nul 2>nul
if errorlevel 1 (
  echo Installing dashboard dependencies...
  ".venv\Scripts\python.exe" -m pip install -r requirements-dashboard.txt
  if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -m streamlit run dashboard\app.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo Dashboard setup or startup failed. Review the message above.
pause
exit /b 1
