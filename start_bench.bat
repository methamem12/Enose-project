@echo off
rem One-click start of the virtual lab bench (Windows). First run installs everything.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo First start: creating a private Python environment, this takes a few minutes...
  py -3 -m venv .venv 2>nul || python -m venv .venv
  if errorlevel 1 (
    echo Python 3.9 or newer is required. Install it from python.org and tick "Add Python to PATH".
    pause
    exit /b 1
  )
)
call ".venv\Scripts\activate.bat"
python -m pip install -q --disable-pip-version-check -r requirements.txt
if errorlevel 1 (
  echo Package install failed: check your internet connection.
  pause
  exit /b 1
)
python check_setup.py
if errorlevel 1 echo The self-check found problems (see above). The bench may still start.
python -m streamlit run bench.py
pause
