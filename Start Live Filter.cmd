@echo off
setlocal
if not exist "%~dp0.venv\Scripts\python.exe" (
    echo Follow the Windows desktop audio setup in README.md first.
    pause
    exit /b 1
)
if "%~1"=="" (
    start "" "%~dp0.venv\Scripts\pythonw.exe" "%~dp0main.py" gui
    exit /b 0
)
"%~dp0.venv\Scripts\python.exe" "%~dp0main.py" --profile windows-live %*
set "filter_exit=%errorlevel%"
if not "%filter_exit%"=="0" pause
exit /b %filter_exit%
