@echo off
setlocal
pushd "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 py -3 -m venv .venv || python -m venv .venv || goto fail
)
".venv\Scripts\python.exe" -c "import pymupdf, sklearn, numpy" 2>nul || (
 echo Installing Python packages. Please wait...
 ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fail
)
".venv\Scripts\python.exe" -X utf8 app.py
:fail
pause
popd
