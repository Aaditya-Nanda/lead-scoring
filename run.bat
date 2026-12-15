@echo off
setlocal
set PYTHONUTF8=1
cd /d "%~dp0"

rem Enable ANSI colors in modern Windows Terminal and recent Windows consoles.
for /f %%a in ('echo prompt $E^| cmd') do set "ESC=%%a"
title Lead Scoring — Local AI Workspace
color 0A
cls
echo.
echo  %ESC%[96m  ╭──────────────────────────────────────────────╮%ESC%[0m
echo  %ESC%[96m  │%ESC%[0m  %ESC%[1;97mLEAD SCORING%ESC%[0m  %ESC%[90m/ local workspace%ESC%[0m             %ESC%[96m│%ESC%[0m
echo  %ESC%[96m  │%ESC%[0m  %ESC%[90mPreparing your app...%ESC%[0m                       %ESC%[96m│%ESC%[0m
echo  %ESC%[96m  ╰──────────────────────────────────────────────╯%ESC%[0m
echo.

if not exist ".venv\Scripts\python.exe" (
    echo  %ESC%[93m[setup]%ESC%[0m Creating Python environment
    python -m venv .venv
    if errorlevel 1 (
        echo  %ESC%[91m[error]%ESC%[0m Could not create environment. Check that Python is installed and on PATH.
        exit /b 1
    )
)

echo  %ESC%[94m[1/4]%ESC%[0m Checking dependencies
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -q -r requirements.txt
if errorlevel 1 (
    echo  %ESC%[91m[error]%ESC%[0m Dependency installation failed.
    exit /b 1
)

echo  %ESC%[94m[2/4]%ESC%[0m Generating sample data
".venv\Scripts\python.exe" -m src.generate_data
if errorlevel 1 (
    echo  %ESC%[91m[error]%ESC%[0m Data generation failed.
    exit /b 1
)

echo  %ESC%[94m[3/4]%ESC%[0m Training lead scoring model
".venv\Scripts\python.exe" -m src.train
if errorlevel 1 (
    echo  %ESC%[91m[error]%ESC%[0m Model training failed.
    exit /b 1
)

echo  %ESC%[94m[4/4]%ESC%[0m Running evaluation
".venv\Scripts\python.exe" -m eval.run_eval
if errorlevel 1 (
    echo  %ESC%[91m[error]%ESC%[0m Evaluation failed.
    exit /b 1
)

echo.
echo  %ESC%[92m[ready]%ESC%[0m Opening %ESC%[1;96mhttp://127.0.0.1:8000%ESC%[0m
echo  %ESC%[90mPress Ctrl+C to stop the server.%ESC%[0m
echo.
".venv\Scripts\python.exe" -m uvicorn app.main:app
if errorlevel 1 (
    echo  %ESC%[91m[error]%ESC%[0m Server exited with an error.
    exit /b 1
)
