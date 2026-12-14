#!/usr/bin/env bash
set -euo pipefail

if [ ! -x ".venv/bin/python" ]; then
    echo "Creating virtual environment in .venv..."
    python3 -m venv .venv || { echo "ERROR: Failed to create virtual environment. Ensure python3 is installed."; exit 1; }
fi

echo "Installing dependencies from requirements.txt..."
.venv/bin/python -m pip install -r requirements.txt || { echo "ERROR: Failed to install dependencies."; exit 1; }

echo "Generating synthetic dataset..."
.venv/bin/python -m src.generate_data || { echo "ERROR: Data generation failed."; exit 1; }

echo "Training model..."
.venv/bin/python -m src.train || { echo "ERROR: Model training failed."; exit 1; }

echo "Running evaluation suite..."
.venv/bin/python -m eval.run_eval || { echo "ERROR: Evaluation failed."; exit 1; }

echo "Starting API and web app at http://127.0.0.1:8000 ..."
.venv/bin/python -m uvicorn app.main:app
