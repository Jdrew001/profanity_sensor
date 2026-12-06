@echo off
setlocal
if not exist "%~dp0.venv\Scripts\python.exe" (
    echo Follow the Windows setup in README.md first.
    pause
    exit /b 1
)
"%~dp0.venv\Scripts\python.exe" "%~dp0main.py" media %*
set "filter_exit=%errorlevel%"
if not "%filter_exit%"=="0" pause
exit /b %filter_exit%
