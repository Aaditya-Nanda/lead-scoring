@echo off
setlocal
set PYTHONUTF8=1

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment in .venv...
    python -m venv .venv
    if errorlevel 1 (
        echo ERROR: Failed to create virtual environment. Ensure Python is installed and on PATH.
        exit /b 1
    )
)

echo Installing dependencies from requirements.txt...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install dependencies.
    exit /b 1
)

echo Generating synthetic dataset...
".venv\Scripts\python.exe" -m src.generate_data
if errorlevel 1 (
    echo ERROR: Data generation failed.
    exit /b 1
)

echo Training model...
".venv\Scripts\python.exe" -m src.train
if errorlevel 1 (
    echo ERROR: Model training failed.
    exit /b 1
)

echo Running evaluation suite...
".venv\Scripts\python.exe" -m eval.run_eval
if errorlevel 1 (
    echo ERROR: Evaluation failed.
    exit /b 1
)

echo Starting API and web app at http://127.0.0.1:8000 ...
".venv\Scripts\python.exe" -m uvicorn app.main:app
if errorlevel 1 (
    echo ERROR: Server exited with an error.
    exit /b 1
)
