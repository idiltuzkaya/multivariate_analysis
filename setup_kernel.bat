@echo off
REM Creates a virtual environment, installs the packages and registers the Jupyter kernel "stat467".
REM Usage (Windows): double-click this file or run setup_kernel.bat
cd /d "%~dp0"
python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m ipykernel install --user --name stat467 --display-name "Python 3 (stat467)"
echo Done. Open any notebook and pick the kernel "Python 3 (stat467)".
pause

